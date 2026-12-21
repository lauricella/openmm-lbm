# Architecture

openmm-lbm follows the structure of the OpenMM example plugin
(https://github.com/openmm/openmmexampleplugin). The HIP platform follows openmm-torch.

## Files

| Path | Content |
|---|---|
| `openmmapi/include/LBMForce.h`, `openmmapi/src/LBMForce.cpp` | public API: parameters, coupled particles, access to the fluid |
| `openmmapi/include/LBMKernels.h` | `CalcLBMForceKernel`, the interface every platform implements, and `LBMLatticeParameters` |
| `openmmapi/include/internal/LBMForceImpl.h`, `openmmapi/src/LBMForceImpl.cpp` | checks the setup, computes the lattice parameters for all platforms (Invariants, below), prints the warnings, writes and checks the header of the checkpoints; with the domain decomposition it gathers and scatters the fields and the state of the fluid, and writes and reads the checkpoint files and the VTK files of the fluid with `LBMParallelFile` |
| `openmmapi/include/internal/LBMDecomposition.h`, `openmmapi/src/LBMDecomposition.cpp` | `LBMDecomposition`: the blocks of the domain decomposition and every MPI call of the plugin (collective errors, sums in rank order, the exchanges, gathering and scattering); `LBMParallelFile`: the files written and read by all the ranks together with MPI-IO, each rank the nodes of its domain at their place in an array of the lattice (checkpoint files, VTK files of the fluid); the initialization of MPI on first use and its finalization (`finalizeMPI()`, which the Python module calls when the script ends). The only file that includes `mpi.h`; its MPI code is compiled only with `OPENMM_LBM_MPI`, and without it there is one domain and the files use the standard library |
| `openmmapi/include/internal/D3Q19.h` | velocity set, weights, opposite velocities, ordering of the populations, equilibrium and its deviation from the rest equilibrium, Hermite polynomial $`H^{(2)}`$, regularized non-equilibrium part, Guo forcing, orthogonal basis of Lulli et al. and random part of the fluctuating fluid (host code) |
| `openmmapi/include/internal/LBMBoundaries.h` | `LBMBoundaries`: finds the boundary nodes of regularized walls and open faces, with the bits of their unknown and solid directions, what each one imposes and the face that gives it, and the links of the bounce-back walls from the fluid nodes to the solid nodes (host code, used by every platform) |
| `openmmapi/include/internal/LBMStencils.h` | `LBMStencils`: the kernels of the interpolation stencils and the weights of the nodes along an axis, with the indices stopped at open faces and the repeated nodes merged (host and Reference code; the GPU kernels follow the same formulas) |
| `platforms/reference/` | `ReferenceCalcLBMForceKernel`: plain C++ in double precision, the correctness reference |
| `platforms/common/` | `CommonCalcLBMForceKernel` and the device kernels (`src/kernels/*.cc`), written once in the OpenMM common compute dialect |
| `platforms/cuda/`, `platforms/opencl/`, `platforms/hip/` | only the kernel factories, which create `CommonCalcLBMForceKernel` with the context of the platform (on CUDA its subclass `CudaCalcLBMForceKernel`, which gives the MPI library the address of the device buffers of the exchange, `getDeviceAddress()`; on OpenCL its subclass `OpenCLCalcLBMForceKernel`, step 3 below; the CUDA and HIP factories also pass the platform property `DeterministicForces`), and the tests |
| `serialization/` | XML proxy of `LBMForce` (parameters only; version 9, which reads versions 1 to 8) |
| `python/` | SWIG wrapper `openmmlbm`, with the Python helpers `LBMTemperatureReporter`, `LBMVTKReporter`, `saveCheckpoint()`, `loadCheckpoint()` and `LBMCheckpointReporter`, and its tests (`TestExamples.py` runs every script of `examples/` for a few steps) |
| `examples/` | example scripts (`examples/README.md`) |
| `tests/TestLBMForce.h` | tests shared by all platforms; each platform has a `Test<Platform>LBMForce.cpp` |
| `tests/TestLBMFluid.h` | tests of the fluid on its own, `runFluidTests()`, and of the walls, with both wall schemes, and the open faces, `runWallTests()`, on every platform (`docs/validation.md`) |
| `tests/TestLBMCoupling.h` | tests of the particle-fluid coupling, `runCouplingTests()`, on every platform |
| `tests/TestLBMCentered.h` | tests of the centred drag, `runCenteredTests()`, which also runs the coupling tests that do not depend on the drag with the centred one, on every platform |
| `tests/TestLBMFluctuations.h` | tests of the fluctuating fluid, `runFluctuationTests()`, on every platform |
| `tests/TestLBMStencils.h` | tests of the interpolation stencils, `runStencilTests()`, on every platform (a few on the Reference platform only) |
| `devtools/`, `.github/workflows/CI.yml` | continuous integration and its conda environments; `devtools/check_user_guide.py` runs the Python blocks of `docs/user_guide/` and checks their output; `devtools/check_mpi_decomposition.py` checks that a run of `python/tests/mpi_decomposition.py` has passed (exit code, `FAILED` lines, every line of every rank); `devtools/explicit_drag_stability.py` computes the stability thresholds of the explicit drag from the linearized operator of one step (`docs/theory.md`, section 2) |

## Libraries

| Library | Installed in | Content |
|---|---|---|
| `libOpenMMLBM` | `lib/` | API, implementation of the force, serialization |
| `libOpenMMLBMReference` | `lib/plugins/` | Reference platform |
| `libOpenMMLBMCUDA`, `libOpenMMLBMOpenCL`, `libOpenMMLBMHIP` | `lib/plugins/` | GPU platforms (factory + common implementation) |

OpenMM loads the libraries in `lib/plugins/` at startup. A GPU platform library is only usable when
the corresponding OpenMM platform is available. For example, `libOpenMMLBMCUDA` needs the CUDA driver.

## Data flow

1. **Context creation.**
   - `LBMForceImpl::initialize()` checks the integrator (Verlet), the box (rectangular, cubic cells),
     the viscosity ($`\tau > 1/2`$), the solid nodes, the faces and the coupled particles.
   - It computes `LBMLatticeParameters` and passes them to the kernel of the platform.
   - The kernel allocates the fluid and sets it to equilibrium.
   - With the domain decomposition (`docs/theory.md` section 8), `computeLatticeParameters()` resolves the
     decomposition (`LBMDecomposition::resolve()`, the zeros with `MPI_Dims_create`) and checks the lattice and its
     largest domain against the 32-bit indices of the plugin; `initialize()` refuses an `AndersenThermostat` or a
     Monte Carlo barostat. The kernel's `initialize()` checks over the ranks that all use the same platform and
     precision and, on CUDA and HIP with coupled particles, that `DeterministicForces` is on; it lists the frame and
     the interior of the block and the slots exchanged with each rank, and exchanges the halo of the fields that are
     exchanged.
2. **Integration step.** `VerletIntegrator::step()` calls `ContextImpl::updateContextState()`, which calls
   `LBMForceImpl::updateContextState()`, which calls the kernel's `beginStep()`; the kernel records the step count of
   the Context, which times the momentum removal and the Mach number check. Then `LBMForceImpl::calcForcesAndEnergy()`
   checks that the step size has not changed and calls the kernel's `execute()`. The first `execute()` after
   `beginStep()` advances the fluid by one lattice step (moments, momentum removal, coupling of the particles,
   collision, with the random part of a fluctuating fluid, and streaming, the bounce-back at the fluid nodes next to
   the solid nodes with the `BounceBack` wall scheme, then the rebuild of the boundary nodes of regularized walls and
   open faces; see `docs/theory.md` sections 1, 2 and 7) and adds the coupling forces of the step to the particles.
   The other force evaluations (`getState()`, for example) do not advance the fluid: they add the coupling forces of
   the next step, computed on the current fluid without its reaction, as OpenMM does for every force. The random
   numbers of a step are drawn once, by the first evaluation that needs them, and reused by the step. Before the first
   step of the Context the coupling forces are zero. A repeated evaluation of a step (OpenMM repeats all the
   evaluations of a step when it enlarges the neighbour list of a nonbonded force) is recognized because the step count
   of the Context has not been incremented yet, and it adds the forces of the step again. `beginStep()` also reverses
   the velocity of a coupled particle whose nearest node is solid and that moves into the wall
   ($`\mathbf v\cdot\mathbf n > 0`$). Every platform does all of this. With the domain decomposition `beginStep()` also
   compares the copies of the particles over the ranks when due (the first lattice step, then with the period of the
   Mach number check), and the lattice step collides the frame of the block, starts the exchange of its populations,
   collides the interior and then waits for the exchange. The coupling forces are downloaded after the coupling and
   summed over the ranks (`MPI_Allreduce`) and uploaded: with the nearest node in a lattice step once the collision of
   the interior is queued, so that the device collides while they travel (`startParticleForceSum()`,
   `finishParticleForceSum()`), otherwise right away. The kernel's `initialize()` lists the boundary
   nodes once with `LBMBoundaries` (`internal/LBMBoundaries.h`, the same code on every platform): the fluid nodes next
   to solid nodes with regularized walls, and the nodes of the open faces, with the bits of their unknown directions
   and what each one imposes. `ReferenceCalcLBMForceKernel::applyBoundaries()`, and the kernel `applyBoundaries` on
   the other platforms (step 3), rebuild them after the streaming, each node from its own populations and the solid
   slots it wrote itself. With the centred drag (`LBMForce::Centered`) the coupling needs the other forces on the
   particles: `LBMForceImpl::initialize()` checks that `LBMForce` is the last force of the System and that there are
   no virtual sites. On the Reference platform, when its `execute()` runs, OpenMM's force array already holds the sum
   of the other forces; `ReferenceCalcLBMForceKernel::coupleParticlesCentered()` reads them, sorts the keys
   $`\mathrm{node}\cdot N_p + i`$, solves the drag of each node in closed form (`docs/theory.md` section 2, Solution
   of the centred drag) and gives the node the reaction $`-\mathbf S`$; with an interpolation stencil
   `coupleParticlesStencil()` and `coupleParticlesCenteredStencil()` interpolate and spread with the weights of the
   stencils, the centred drag solved by conjugate gradients (`docs/theory.md` section 9). On the CUDA, OpenCL and HIP platforms
   `execute()` does nothing: `CommonCalcLBMForceKernel::initialize()` registers a `ForcePostComputation`
   (`CenteredDragPostComputation`), which OpenMM calls at the end of every force evaluation, when its force buffers
   hold all the other forces, and which does the work of `execute()` (step 3).
3. **Lattice step on the CUDA, OpenCL and HIP platforms** (`CommonCalcLBMForceKernel::advanceFluid()`,
   kernels in `platforms/common/src/kernels/lbmFluid.cc` and `lbmCoupling.cc`):

   | Kernel | Threads | Reads | Writes |
   |---|---|---|---|
   | `reflectParticles` (in `beginStep()`, with coupled particles and solid nodes) | one per atom | positions, velocities, solid mask | velocities of the reflected particles, their momentum given to the wall |
   | `computeFluidMoments` | one per node | populations | $`\rho - 1`$, $`\mathbf j`$, $`\Pi^{\mathrm{neq}}`$ of the node |
   | `sumFluidMomentum` (when the removal is due) | work groups of 64 | $`\rho - 1`$, $`\mathbf j`$ | one partial sum per group |
   | `computeFluidCenterVelocity` | one work group | partial sums | $`\mathbf u_{\mathrm{cm}}`$ |
   | `removeFluidMomentum` | one per node | $`\rho - 1`$, $`\mathbf u_{\mathrm{cm}}`$ | $`\mathbf j`$ |
   | `coupleParticles` (explicit drag, with coupled particles) | one per atom | positions, velocities, moments of the nearest node, OpenMM's random numbers | force of the particle, its key $`\mathrm{node}\cdot N_p + i`$, the random numbers of the step (`noise`) when it draws them, the reaction at a solid node (wall momentum) |
   | `prepareCenteredDrag` (centred drag, with coupled particles) | one per atom | positions, velocities, OpenMM's force buffers (the other forces), OpenMM's random numbers | $`\tilde{\mathbf v} = \mathbf v + \Delta t\,\mathbf F_c/(2m)`$ and random force of the particle, its key $`\mathrm{node}\cdot N_p + i`$, `noise` when it draws the random numbers |
   | OpenMM's `ComputeSort` (explicit drag: in a lattice step; centred drag: in every evaluation) | | keys | sorted keys |
   | `sumCellReactions` (explicit drag, in a lattice step) | one per key | sorted keys, forces | the reaction of each node, written by its first key |
   | `solveCenteredDrag` (centred drag) | one per key | sorted keys, $`\tilde{\mathbf v}`$, random forces, moments of the node, body acceleration | the forces of the particles of each node, written by its first key; in a lattice step also the reaction $`-\mathbf S`$ of the node, and at a solid node $`-\mathbf S`$ as wall momentum |
   | `collideAndStream` | one per node (solid nodes do nothing); with the domain decomposition one per node of a list, run for the frame of the block and then for its interior | moments and reaction of the node; with a fluctuating fluid, four float4 of OpenMM's random numbers per node, drawn after those of the particles, and the coefficients of the basis | the 19 populations it sends to the neighbours |
   | `packPopulations`, `unpackPopulations` (with the domain decomposition: packing after the `collideAndStream` of the frame, unpacking after that of the interior and the end of the exchange) | one per slot | the populations pushed into the halo; the buffer received from the other ranks | the buffer sent to the other ranks (from the device with CUDA-aware MPI on CUDA, through the host otherwise); the populations of the nodes of the block that come from other ranks |
   | `clearCellReactions` | one per key | sorted keys | zero reaction at the nodes of the step |
   | `bounceBack` (with solid nodes and the `BounceBack` wall scheme) | one per fluid node next to a solid node | the populations that the node sent into its solid neighbours, except across an open face (`wallNodes`, `wallLinks`) | the same populations, as its own populations in the opposite directions |
   | `computeWallExchange` (with solid nodes and the `BounceBack` wall scheme) | one per solid node | populations that the fluid neighbours sent into the solid node, except across an open face (the links of `solidLinks`; with the domain decomposition only those to fluid nodes of the block) | its momentum exchange |
   | `applyBoundaries` (with regularized walls or open faces) | one per boundary node | populations of the node and the solid slots it wrote in the streaming, its moments of the step, velocities and densities of the faces, body acceleration, relaxation rate; with a fluctuating fluid four float4 of OpenMM's random numbers per boundary node, after those of the nodes, or five when the lattice has regularized walls or `DensityVelocity` faces, whose nodes also read the first two float4 of the random numbers of their own collision | its rebuilt unknown populations and, next to solid nodes, its momentum exchange |
   | `computeMaxFluidSpeed` (when the Mach check is due) | work groups of 64 | populations | one maximum per group, reduced on the host |
   | `applyCouplingForces` (with coupled particles, in every force evaluation that includes forces) | one per atom | coupling forces | OpenMM's fixed point force buffer |

   With the exchange of the halo of the density or the velocity, `packFields` (one thread per node sent) copies
   $`\rho - 1`$ and $`\mathbf j`$ of the nodes of the block in the halo of other ranks into a buffer, at the end of the
   lattice step, when the Context is created and when the state is set. With the domain decomposition and coupled
   particles the same kernel packs the moments of the coupling halo before every coupling
   (`exchangeCouplingHalo()`), which `unpackCouplingHalo` then places. When the populations are uploaded in parts
   (more than 2 GB, `docs/theory.md` section 8), `copyPart` copies each part from a smaller array into its place.
   With the domain decomposition `computeFluidCenterVelocity` writes the four sums of the block, which the host adds
   in rank order and uploads as $`\mathbf u_{\mathrm{cm}}`$.

   The moments are stored component by component, $`[k\cdot\mathrm{numNodes} + \mathrm{node}]`$, so that consecutive
   threads read consecutive addresses; the Reference platform stores them node by node. With the domain decomposition
   (`DOMAIN_DECOMPOSITION`, `docs/theory.md` section 8) the arrays hold the block of the rank and a layer of halo nodes
   (two with the `Keys` stencil)
   along the divided axes (`PAD_X`, `PAD_Y`, `PAD_Z`; the extents `SX`, `SY` and `NUM_STORED` entries per component),
   and `STORAGE_INDEX` and `neighborIndex()` give the position of a node; the coupling kernels also get the size of the
   lattice (`GNX`, `GNY`, `GNZ`) and the first node of the block (`OX`, `OY`, `OZ`). There the node of a sort key is the
   position of the node in the arrays of the block; a particle whose nearest node belongs to another rank gets no
   coupling force and the key $`(N_{\mathrm{stored}} + \mathrm{node})\,N_p + i`$, past every node of the block
   (`otherRankKey()`); `reflectParticles` reads the mask of the whole lattice, and only rank 0 counts the momentum given
   to the walls (the other ranks compile with `SKIP_REFLECTION_MOMENTUM`). Without the decomposition `STORAGE_INDEX` and
   `neighborIndex()` reduce to the node index and to the periodic wrap of the lattice. With solid nodes, the kernels are compiled with `HAS_SOLID_NODES` and read a
   mask of the fluid nodes; without them they do not read it. With boundary nodes they are also compiled with
   `HAS_BOUNDARY_NODES` (the boundary nodes are fluid nodes in the mask); `OPEN_X`, `OPEN_Y` and `OPEN_Z` mark the axes
   with open faces, across which the bounce-back returns nothing; with the `BounceBack` wall scheme they are compiled
   with `BOUNCE_BACK_WALLS`. `getWallForce()` sums the momentum exchange of the last step on the host, of the solid
   nodes with bounce-back or of the nodes of regularized walls, and adds the static part of the weights $`w_q`$,
   computed once in `initialize()`, so a step costs no transfer. The atoms are addressed through OpenMM's atom index
   array, since OpenMM may reorder them: every per-particle array is indexed by the position of the particle in the list
   of the force. Every force evaluation that includes forces runs `applyCouplingForces`, which adds the coupling forces
   to OpenMM's force buffer: in the evaluation of a step, those of the step; between steps, those of the next step,
   computed by `computeFluidMoments`, the momentum removal if due and `coupleParticles` (explicit drag) or
   `prepareCenteredDrag`, the sort and `solveCenteredDrag` (centred drag), without the reaction on the fluid; in a
   repeated evaluation of a step, those of the step again, without computing them. The random numbers of a step are
   copied from OpenMM's generator into the array `noise` once, by the first `coupleParticles` or `prepareCenteredDrag`
   that needs them (`drawNoise`), and reused by the step. With the centred drag all of this runs in the
   post-computation, which reads the other forces from OpenMM's fixed point buffer and, on the OpenCL platform, also
   from its floating point buffers, which OpenCL adds to the fixed point one only after the post-computations. The
   OpenCL factory creates a subclass of the common kernel, `OpenCLCalcLBMForceKernel`, whose `hasFloatForceBuffers()`
   returns true; with the centred drag the coupling kernels are then compiled with `HAS_FLOAT_FORCE_BUFFERS`, and
   `prepareCenteredDrag` gets the buffers and their number on first use, since OpenMM creates them after the forces are
   initialized. The post-computation does nothing if `LBMForce`'s force group is not requested, or if OpenMM has marked
   the evaluation as invalid (neighbour list overflow): the repeated evaluation then does the step.

   **With an interpolation stencil** (`setInterpolationStencil()`, `docs/theory.md` section 9) the coupling uses other kernels of `lbmCoupling.cc`, all under `#ifdef STENCIL_WIDTH` (2, 3 or 4 nodes
   per axis, `STENCIL_SIZE` per stencil), so that the programs of the nearest node do not change. Each slot $`e`$ of a
   stencil, $`e = i\cdot\mathrm{STENCIL\_SIZE} + \mathrm{slot}`$ for particle $`i`$, has its weight; each particle has
   the first nodes of its stencil along the three axes and, with the three-point and `Keys` stencils, one sort key,
   $`\pi(b)\cdot N_p + i`$ (the trilinear stencil keeps one key per slot, see below). Here $`b`$ is the
   brick of the lattice that holds the first node of its stencil: bricks of $`4^3`$ nodes (`BRICK_SIZE`), the last brick
   of an axis taking the rest of it, so that every brick has at least as many nodes as a stencil along an axis. $`\pi`$
   is the permutation of `particleKey()` (`BRICK_SCRAMBLE`), so that OpenMM's sort with buckets of equal width gets
   keys spread over their range. The keys are the same on every rank. After the sort the **segments** of the nodes are
   built, one per node that a stencil reaches, with its entries, the slots that fall on the node, in particle order:
   one work group per brick of nodes reads the particles of the at most 8 bricks whose stencils can reach it, merged in
   particle order, counts the slots that fall on each node and writes the segments, and one thread per segment then
   writes its entries. Along
   the axes with open faces (`OPEN_X`, `OPEN_Y`, `OPEN_Z`) the nodes of a stencil stop at the last nodes, and a node in
   several slots of an axis keeps the sum of their weights in its first slot (`stencilAxis()`, as in
   `internal/LBMStencils.h` on the Reference platform); such slots are entries of the same node. Until version 0.5.1
   every slot of these stencils had a sort key, and the segments were those of the sorted keys; the sums run in the
   same order, and the results are the same bit for bit, except rounding differences of the three-point stencil with
   the explicit drag on CUDA (CHANGELOG, 0.6.0).

   | Kernel | Threads | Reads | Writes |
   |---|---|---|---|
   | `coupleParticlesStencil` (explicit drag) | one per atom | positions, velocities, moments of the nodes of the stencil (with the decomposition, of the block and of the coupling halo), OpenMM's random numbers | force of the particle (zero on the ranks that do not own its nearest node), weights of its slots, first nodes of its stencil and its key, in a lattice step the reaction on its solid nodes as wall momentum |
   | `prepareCenteredStencil` (centred drag) | one per atom with the trilinear stencil; with the three-point and Keys stencils one per slot, in work groups of 64/`STENCIL_SIZE` atoms, then four threads per atom add the slots in order | as `prepareCenteredDrag`, and the moments of the nodes of the stencil | right-hand side $`b_k/m_k`$ and diagonal of the linear system (zero on the ranks that do not own the particle), weight, $`\xi/\rho`$ and node of every slot, first nodes of the stencil and key of the particle |
   | `countKeySegments`, `scanKeySegments`, `listKeySegments` (trilinear stencil, after every sort, `listKeySegments()`) | work groups of 64 keys; one work group; work groups of 64 keys | sorted keys, weights of the slots | the first key and the node of each segment (the keys of one node), the weight and particle of each sorted key, with the centred drag the segment of each slot; integer counts and a scan in a fixed order |
   | `findBrickStarts`, `listCandidates`, `flagBricks`, `writeActiveBricks`, `countBrickSegments`, `scanBrickChunks`, `scanBrickTotals`, `listBrickSegments`, `writeSegmentEntries`, `findChunkSegments` (three-point stencil and `Keys`, after every sort, `listKeySegments()`) | one per brick; one per particle; one per brick; one per brick; work groups of 256 threads, four bricks of nodes each; one work group per 64 bricks; one work group; one work group of 256 threads per brick of nodes, four threads per node; one per segment; one per chunk of 64 entries | sorted keys, first nodes of the stencils, weights of the slots | where each brick starts in the sorted keys; the particle and first nodes of each sorted key; the list of the bricks with candidates; per brick the nodes that the stencils reach, their slots and the candidates, turned into offsets by integer scans in a fixed order; the first entry and node of each segment, and the candidates of the brick merged in particle order (binary searches between the sorted ranges) with how many of their slots fall on each node of the brick along each axis; the weight and particle of each entry (the slots of a particle in slot order), with the centred drag the segment of each slot; the first segment of each chunk of 64 entries |
   | `gatherSegmentDensity`, `stencilInterpolationWeights` (centred drag with the domain decomposition) | one per segment; one per slot | nodes of the segments, densities of the block; weights, segments of the slots, densities of the segments | the density of the node of each segment (0 outside the block), which the host sums over the ranks (`exchangeSegmentDensity()`); $`\xi/\rho`$ of every slot of every stencil |
   | `startStencilGradients`, `spreadStencilVector`, `multiplyStencilMatrix`, `dotStencilPartials`, `dotStencilFinish`, `advanceStencilGradients`, `updateStencilDirection` (centred drag, the conjugate gradients of `solveStencilDrag()`) | one per particle; work groups of 64 entries, one thread per segment that starts among them; one per particle with the trilinear stencil, with the three-point and Keys stencils one per slot to read the values of the slots, then three per particle; `DOT_GROUPS` work groups, then one | the vectors of the particles, the segments, $`\xi/\rho`$ | the forces of the particles, in `particleForce`; the dot products in `gradientScalars`, which the host reads at every iteration to decide when to stop |
   | `sumStencilReactions` (in a lattice step) | one per segment | segments, weights and particles of their entries, forces | the reaction of each node of the block, summed in particle order |
   | `addStencilWallMomentum` (centred drag with solid nodes, in a lattice step) | one per particle | nodes and weights of its slots, forces | the reaction on its solid nodes as wall momentum |
   | `unpackCouplingHalo` (with the domain decomposition, before every coupling) | one per position of the coupling halo | $`\rho - 1`$ and $`\mathbf j`$ received from the owners (`exchangeCouplingHalo()`, through the host) | the halo of the moments, one or two layers |

   Without random numbers the decomposition gives the forces and the fluid of one domain bit for bit: every sum runs in
   the same order on every rank (`python/tests/mpi_decomposition.py`).
4. **Checkpoints.** `LBMForce::createCheckpoint()` and `loadCheckpoint()` go through `LBMForceImpl`, which writes and
   checks a header (tag, version, platform, grid size, number of coupled particles, from version 2 the drag scheme, from
   version 3 the switch of the fluid fluctuations, from version 4 the wall scheme, from version 5 the types of the
   six faces and from version 6 the interpolation stencil; version 1 is read as the explicit drag, versions 1 and 2 as
   without fluctuations, versions 1 to 3 as with bounce-back walls, versions 1 to 4 as with periodic faces, versions 1
   to 5 as with the nearest node), to the kernel, which writes its state as it is. The
   common kernel writes the size of its floating point type (a checkpoint of single precision is refused in mixed or
   double precision and the reverse, while mixed and double precision, both in double, are not told apart), whether the
   random numbers of the next step are already drawn and whether the fluid has advanced, then the populations, those
   random numbers and the wall momentum of the particles, of the solid nodes and of the nodes of regularized walls. The
   Reference kernel writes the populations, the random numbers of the next step, the wall momentum and its SFMT
   generator, with the Gaussian number kept by its Box-Muller transform. The Python module adds
   `openmmlbm.saveCheckpoint()`, `loadCheckpoint()` and `LBMCheckpointReporter` (in `python/openmmlbm.i`), which store
   an OpenMM checkpoint and the checkpoint of the force in one file. The checkpoint files of `saveCheckpointFile()`,
   which any decomposition can load, are written by `LBMForceImpl::saveCheckpointFile()` through `LBMParallelFile`: a
   head from rank 0 (the header above, the precision, the blocks, the particles), the table of the data of the ranks,
   the populations of the lattice from every rank, and the data of each rank (its OpenMM checkpoint and
   `createRankCheckpoint()` of its kernel, which is what `createCheckpoint()` writes except the populations).
   `loadCheckpointFile()` loads the data of the rank with the same decomposition, and otherwise sets the particles from
   the head and calls `resetRankState()` of the kernel (`docs/theory.md`, section 8). With more than one domain the
   Python functions use these files. `loadCheckpointFile()` also loads the files that `openmmlbm.saveCheckpoint()`
   writes with one domain (tag `OPENMMLBM-CHECKPOINT-1`), but only into a Context with one domain; with the same
   decomposition it loads the OpenMM checkpoint of the rank, sets the fluid with `setFluidState()` and then the rest of
   the state of the rank with `loadRankCheckpoint()`. A file is written as `<path>.tmp` and renamed when it is complete.
5. **Fluid access.** `getFluidFields()`, `getFluidState()` and `setFluidState()` go from `LBMForce`,
   through `LBMForceImpl`, to the kernel. The common implementation computes density and momentum on
   the device (`computeFluidMoments`), then converts them to OpenMM units on the host. The kernels give the domain of
   the rank, with its halo on request; with more than one domain `LBMForceImpl` gathers the fields and the state on
   rank 0, or scatters the state from it, through `LBMDecomposition` (`MPI_Gatherv`, `MPI_Scatterv`).

## The sort of the coupling and the segments of the stencils

**Why there is a sort.** The reactions of the coupled particles on the nodes are summed without atomic operations and
in a fixed order (Invariants, below): one thread writes each node, and adds the contributions of its particles in
particle order. So the GPU platforms gather the contributions by node: they sort keys that hold the node, and the keys
of a node become contiguous. The sort is OpenMM's `ComputeSort`, a bucket sort: it computes the range of the keys, puts
them into buckets of equal width and sorts each bucket in a work group. Its cost has shaped the coupling three times.

1. **Nearest node, since version 0.1.0.** One key per particle, $`\mathrm{node}\cdot N_p + i`$. Until version 0.4.0
   the keys went to the sort as they were, and OpenMM chose its buckets from 64 keys taken at fixed intervals of the
   array, which is in particle order. With the beads of copies of a protein in order, all the samples came from one
   layer of copies, and 97% of the keys went into one bucket: 7.4 ms of a step of 8.7 ms on an A100. Since version
   0.5.0 the sort uses a permutation of the node, $`\pi(n) = a\,n \bmod N`$ (`CouplingSortTrait`), and buckets of
   equal width; the order of the keys of a node, and so the results, did not change (`docs/theory.md`, section 2).
2. **Interpolation stencils, versions 0.5.0 and 0.5.1.** One key per slot of a stencil,
   $`\pi(\mathrm{node})\cdot N_p S + e`$, that is $`N_p S`$ keys ($`3.6\cdot10^6`$ for 56320 beads with `Keys`), and
   after the sort the segments of the keys (one per node) were listed by a count, a scan and a list in a fixed order.
   OpenMM's sort always computes the range of the keys, in a single work group: with `Keys` on the crowded beads of
   `docs/validation.md` this pass took 1.9 ms, the whole sort 2.8 ms and the list of the segments 0.5 to 0.8 ms of a
   step of 5.5 ms (explicit drag) or 10.5 ms (centred drag) on an A100.
3. **Since version 0.6.0, with the three-point stencil and `Keys`.** One key per particle, so that the sort takes
   0.13 ms, and the segments are built from it by the kernels of the plugin, as below. The sums run in the same order
   as before. **The trilinear stencil keeps one key per slot** (Two ways, below).

**Bricks.** The cell of a particle along an axis is the first node of its stencil, wrapped into the lattice or, along
an axis with open faces, moved into it. The cells are grouped into bricks of $`4^3`$ nodes (`BRICK_SIZE`), the last
brick of an axis taking the rest of it, so that every brick has at least as many nodes as a stencil along an axis, or
the whole axis. A stencil that reaches a node then has its cell in the brick of the node or in the one before, along
each axis: at most 8 bricks of cells can reach a brick of nodes. An array with an entry per cell would be as large as
the lattice on every rank, since with the domain decomposition every rank builds the segments of all the stencils
(0.5 GB per rank at $`512^3`$ nodes); the arrays of the bricks are 64 times smaller. The key of particle $`i`$ is
$`\pi(b)\cdot N_p + i`$, $`b`$ its brick and $`\pi`$ a permutation (`BRICK_SCRAMBLE`) that spreads the keys over their
range wherever the particles are, so that the buckets of equal width stay small.

**The kernels**, after the sort (`listKeySegments()` in `CommonLBMKernels.cpp`, table above):
1. `findBrickStarts` finds where each brick starts in the sorted keys (binary searches), and `listCandidates` writes
   the particle and the first nodes of the stencil of each sorted key.
2. `countBrickSegments` counts, for each brick of nodes, the nodes that the stencils reach, the slots that fall on
   them and the candidates, the particles of its 8 bricks of cells. Two scans in a fixed order (`scanBrickChunks`,
   `scanBrickTotals`) turn the counts into offsets.
3. `listBrickSegments`, one work group per brick of nodes, reads the candidates into local memory **merged in
   particle order**: the candidates of a brick of cells are sorted by particle, and the position of a candidate is its
   position in its brick plus, for each other brick, the number of candidates with a smaller index, found by a binary
   search. For each candidate it also computes how many slots of its stencil fall on each node of the brick along each
   axis, 3 bits per node in an integer, so that testing a candidate against a node is a product of three shifted
   counts. It writes the segments, the first entry and the node of every node that the stencils reach, and copies the
   merged candidates to a list in global memory.
4. `writeSegmentEntries`, one thread per segment, writes the entries of its node from the list of the brick of the
   node: for each candidate in particle order and each of its slots that falls on the node in slot order, the weight,
   the particle and, with the centred drag, the segment of the slot.
5. `findChunkSegments` finds the first segment of each chunk of 64 entries, which `spreadStencilVector` uses.

The segments hold the same entries in the same order as the sorted keys of version 0.5.1, so the kernels that use them
(the reactions, the product of the conjugate gradients, the densities of the nodes with the decomposition) are those of
that version, reading the node of a segment instead of its key. The order of the segments changes (by brick instead of
by permuted node), but no sum runs over it.

**What the design came from** (profiles with Nsight Systems and Nsight Compute on an A100, crowded beads with `Keys`):
- **One thread per node, with each thread merging the lists of its candidates by itself, in registers: 4.6 ms.**
  The merged list is now built once per brick, in local memory.
- **Occupancy.** OpenMM launches at most a fixed number of work groups (744 on an A100): with one brick of 64 nodes per
  group of 64 threads the device ran at 16% occupancy. The count takes four bricks per group of 256 threads
  (`BRICKS_PER_GROUP`).
- **Load balance.** In the list, four bricks per group made the threads wait at the barriers for the brick of the group
  with most candidates, so the list takes one brick per group, with four threads per node on contiguous blocks of the
  merged candidates (the counts of the earlier blocks give where each one writes, which keeps the order). With
  `Keys` only about a fifth of the nodes of the bricks receive entries, and writing them one thread per node left most
  threads waiting, so the entries are written one thread per segment.
- **pocl.** A `continue` before a barrier, in a loop that had other barriers, made pocl's compiler write wrong
  segments, although the branch was the same for all the threads of the group: the kernels of the bricks have no
  early exit before a barrier.

- **Empty bricks.** On a large lattice with dilute particles most bricks of nodes have no candidates, and visiting all
  of them, with the barriers of their work groups, made the step longer than with one key per slot (on four A100s with
  $`240^3`$ nodes). A thread per brick counts its candidates (`flagBricks`), a scan lists the bricks that have any
  (`writeActiveBricks`), and the count and the list visit only those.

**Two ways.** The kernels write the same segments either way, so the kernels that use them are the same for the three
stencils; the way is chosen when the program is compiled (`SLOT_KEYS`, defined with the trilinear stencil).
- **Trilinear stencil: one key per slot, as until version 0.5.1.** The keys of the slots (`stencilKey()`, a permutation
  of the node, `STENCIL_SCRAMBLE`) are sorted by OpenMM, and `countKeySegments`, `scanKeySegments` and
  `listKeySegments` list the segments of the sorted keys, writing also the node of each segment
  (`STENCIL_UNSCRAMBLE`). Its 8 keys per particle sort in about 0.3 ms with 56320 beads, and building the segments
  through the bricks takes longer than the sort it saves. Measured on the whole step, 512 copies of SOD1, explicit /
  centred drag, milliseconds per step, with the bricks against one key per slot: one A100 and $`120^3`$ nodes,
  1.95 / 2.83 against 1.60 / 2.51 (22% and 13% longer); four A100s and $`120^3`$ nodes, 2.56 / 4.85 against
  2.42 / 4.38; four A100s and $`240^3`$ nodes, 7.46 / 9.00 against 6.57 / 8.51 (14% and 6% longer). The runs on
  four GPUs are single runs, and on four GPUs runs of the same program scatter by up to 1.4 ms (`docs/validation.md`);
  the difference on one GPU is well above the scatter there.
- **Three-point stencil and `Keys`: one key per particle, through the bricks**, as above. With 27 and 64 slots per
  particle the sort of a key per slot cost more than building the segments: with the crowded beads on one A100 the
  sort and the segments take 0.9 instead of 1.3 to 1.4 ms with the three-point stencil and 1.6 instead of 3.3 to 3.7
  with `Keys`, and the step is 24% and 41% shorter with the explicit drag (`docs/validation.md`).

## Invariants

- **Unit conversion in two documented steps.** `LBMForceImpl::computeLatticeParameters()` validates the setup and
  computes $`\tau`$, $`\omega`$, the initial velocity, the body acceleration and the velocities and densities of the
  faces in lattice units; it passes $`\Delta x`$, $`\Delta t`$, the density, the friction and $`k_BT`$ in OpenMM units
  (`LBMLatticeParameters`). The kernels convert the per-particle quantities with the same factors on every platform:
  masses in units of the cell mass $`m_c = \rho_0\Delta x^3`$, $`\gamma = \text{friction}\cdot\Delta t`$,
  $`k_BT\,\Delta t^2/(m_c\Delta x^2)`$, velocities with `getVelocityScale()` $`= \Delta x/\Delta t`$ and forces with
  $`m_c\Delta x/\Delta t^2`$ (`docs/theory.md`, section 3).
- **Same conventions everywhere.** Every platform uses the population ordering and the node index of
  `D3Q19.h`, and stores the populations as deviations $`f_q - w_q`$ from the rest equilibrium, so
  `getFluidState()` is portable across platforms.
- **Precision.** The fluid is stored in the "mixed" type of the platform (float in single precision,
  double otherwise); Reference uses double.
- **No atomic operations in the plugin kernels**, and the fluid is advanced once per step (see
  `docs/theory.md`).

## Adding a device kernel

1. Write it in `platforms/common/src/kernels/<file>.cc` with the common macros (`KERNEL`, `GLOBAL`,
   `GLOBAL_ID`, `GLOBAL_SIZE`, `real`, `mixed`, ...).
2. At build time CMake turns every `.cc` file into a string `CommonLBMKernelSources::<file>`.
3. Compile it at runtime with `cc.compileProgram(CommonLBMKernelSources::<file>, defines)` in
   `CommonCalcLBMForceKernel`.
4. Add the same algorithm to `ReferenceCalcLBMForceKernel`, and a test that compares the two: the shared
   C++ tests run on every platform, and the Python tests `test_fluid_agrees_with_reference`,
   `test_coupling_agrees_with_reference` (both drags) and `test_centered_drag_sees_all_forces` compare each
   GPU platform with the Reference platform, or with the closed form, directly.

## Adding a platform

1. Write a kernel factory in `platforms/<platform>/src/`, like `CudaLBMKernelFactory.cpp`, that creates
   `CommonCalcLBMForceKernel` with the `ComputeContext` of the platform. If the platform keeps part of the
   forces in floating point buffers that it adds to the fixed point buffer only after the
   post-computations (as OpenCL does), create a subclass whose `hasFloatForceBuffers()` returns true, as
   `OpenCLCalcLBMForceKernel` does. For the exchange from GPU to GPU with an MPI library that reads the memory of the
   device, override `getDeviceAddress()`, as `CudaCalcLBMForceKernel` does; if the platform has a property like
   `DeterministicForces`, pass it with `setDeterministicForces()`.
2. Add the library in `platforms/<platform>/CMakeLists.txt` and, in the top `CMakeLists.txt`, the option
   `LBM_BUILD_<PLATFORM>_LIB` as for the other platforms: `LBM_OPENMM_PLATFORM()` checks that the OpenMM in
   `OPENMM_DIR` has the platform (its header and its library) and gives the full path of the library, which
   the platform links (the libraries of OpenMM are never linked with `-l`), a test checks the toolkit that
   compiles it, and `LBM_OPTION()` sets the default, says why the platform is not built, and stops `cmake` if
   the option is `ON` for a platform that cannot be built. Add the platform to the summary at the end of the
   file.
3. Add `platforms/<platform>/tests/Test<Platform>LBMForce.cpp`, which calls `runPlatformTests()`,
   `runFluidTests()`, `runWallTests()`, `runCouplingTests()`, `runCenteredTests()`,
   `runFluctuationTests()` and `runStencilTests()` and takes the
   precision as its argument, and register it in `platforms/<platform>/tests/CMakeLists.txt` in the three
   precision modes.
4. Add the platform to the Python tests that compare the GPU platforms with the Reference platform.
