# API reference

`openmmlbm.LBMForce` is an OpenMM `Force`. It is configured with setters before the Context is created,
added to the System with `System.addForce()`, and used with a `VerletIntegrator`. Methods that take a
`context` act on the fluid of that Context.

Values are in OpenMM units (nm, ps, Da, K). Setters accept plain numbers in these units or `Quantity`
objects in units that convert to them (see [units](getting_started.md#units)); a `Quantity` in a unit that
does not convert, such as a density in g/cm³ without the Avogadro constant, raises `TypeError`. Getters
return `Quantity` objects where the quantity has units.

**Give the viscosity and the temperature, always.** The fluid and its coupling to the particles are set with
physical quantities: the kinematic viscosity with
[`setKinematicViscosity()`](#setkinematicviscosityviscosity-getkinematicviscosity), in nm²/ps, and the temperature
with [`setTemperature()`](#settemperaturetemperature-gettemperature), in K. Set both in every script, also when the
defaults (1.0035 nm²/ps, 300 K) would do and also for a run without noise, which is a run at 0 K. The parameters of
the lattice Boltzmann method are not inputs: the relaxation time $`\tau`$ follows from the viscosity, the lattice
spacing and the time step, and $`k_BT`$ in lattice units from the temperature, the fluid density, the lattice spacing
and the time step. `getLatticeParametersInContext()` returns $`\tau`$; the plugin prints $`\tau`$ only in its
warnings, and $`k_BT`$ in lattice units when the fluid fluctuates at a temperature above zero.

- [Summary](#summary)
- [Lattice](#lattice)
- [Fluid properties](#fluid-properties)
- [Driving and initial state](#driving-and-initial-state)
- [Removal of the fluid momentum](#removal-of-the-fluid-momentum)
- [Stability checks](#stability-checks)
- [Solid nodes](#solid-nodes)
- [Open faces](#open-faces)
- [Coupled particles](#coupled-particles)
- [Reading and writing the fluid of a Context](#reading-and-writing-the-fluid-of-a-context)
- [Checkpoints](#checkpoints)
- [Changing parameters in a Context](#changing-parameters-in-a-context)
- [Other methods](#other-methods)
- [Serialization](#serialization)
- [Errors](#errors)

## Summary

| Method | Unit | Default | Change in a Context |
|---|---|---|---|
| `setGridSize(nx, ny, nz)` | nodes | none, required | no |
| `setFluidDensity(density)` | Da/nm³ | 602.214 (water) | no |
| `setKinematicViscosity(viscosity)` | nm²/ps | 1.0035 (water at 20 °C) | no |
| `setBodyAcceleration(acceleration)` | nm/ps² | (0, 0, 0) | yes |
| `setInitialFluidVelocity(velocity)` | nm/ps | (0, 0, 0) | used only at creation |
| `setFluidMomentumRemovalFrequency(frequency)` | steps | 1 | yes |
| `setMachCheckFrequency(frequency)` | steps | 100 | yes |
| `setMachNumberLimit(limit)` | dimensionless | 0.3 | yes |
| `setSolidNodes(nodes)` | node indices | none | no |
| `setWallScheme(scheme)` | | `BounceBack` | no |
| `setFaceBoundary(face, type)` | | `Periodic` | no |
| `setFaceVelocity(face, velocity)` | nm/ps | (0, 0, 0) | yes |
| `setFaceDensity(face, density)` | Da/nm³ | 0, meaning the fluid density | yes |
| `addParticle(particle)`, `setParticle(index, particle)` | particle indices | none | no |
| `setCouplingScheme(scheme)` | | `EulerMaruyama` | yes |
| `setDragScheme(scheme)` | | `Explicit` | no |
| `setInterpolationStencil(stencil)` | | `NearestNode` | no |
| `setFluidFluctuations(fluctuations)` | | `False` | no |
| `setFriction(friction)` | 1/ps | 1.0 | yes |
| `setTemperature(temperature)` | K | 300 | yes |
| `setRandomNumberSeed(seed)` | | 0 | used only at creation |
| `setDomainDecomposition(px, py, pz)` | domains | (1, 1, 1) | no |
| `setParticleCopiesCheck(check)` | | `True` | yes |
| `setDensityHaloExchange(exchange)`, `setVelocityHaloExchange(exchange)` | | `False` | no |

All parameters are read when the Context is created; set `setKinematicViscosity()` and `setTemperature()` in every
script (above). "Change in a Context" tells whether a later change can be applied with [`updateParametersInContext()`](#changing-parameters-in-a-context); the
others need a new Context.

## Lattice

### `setGridSize(nx, ny, nz)`, `getGridSize()`

Number of lattice nodes along x, y and z. It must be set: the default 0 raises an error when the Context is created.
The lattice spans the periodic box of the System, which must be rectangular, with cubic cells:
$`\Delta x = L_x/n_x = L_y/n_y = L_z/n_z`$. `getGridSize()` returns the list `[nx, ny, nz]`.

```python
force.setGridSize(30, 30, 30)
nx, ny, nz = force.getGridSize()
```

The plugin indexes the nodes and the populations with 32-bit integers. The lattice can have at most 2147483647 nodes,
and a domain at most 113025455 nodes, counting the layers of halo nodes along the divided axes (its 19 populations must
have fewer than $`2^{31}`$ entries): $`480^3`$ nodes fit in one domain, $`490^3`$ do not. With one domain the domain
is the whole lattice. A larger lattice or domain is an error when the Context is created; dividing the lattice into
more domains (`setDomainDecomposition()`, below) lifts the limit on the domain on the GPU platforms, while on the
Reference platform every rank stores the whole lattice, which must then hold at most 113025455 nodes. The check counts
one layer of halo nodes; with the Keys stencil the GPU platforms store two, so a domain within a few layers of the
limit can exceed it without an error.

See [the lattice](lattice.md#geometry) for the geometry and the numbering of the nodes.

### `setDomainDecomposition(px, py, pz)`, `getDomainDecomposition()`

The decomposition of the lattice into $`p_x \times p_y \times p_z`$ domains,
one per MPI rank, for runs of the same script in several processes (`srun` or `mpirun`). The default, 1, 1, 1, is
one domain: the whole lattice in one process, without MPI. A 0 lets MPI choose the number of domains along that axis
(`MPI_Dims_create`), with the most domains along z, then y. `getDomainDecomposition()` returns the values that were
set, zeros included; [`getLocalDomain()`](#getlocaldomaincontext) gives the domain of the rank in a Context. On the
GPU platforms divide z and y rather than x, along which the nodes are consecutive in memory: a block divided along x
takes 30% to 90% more time per step
([validation](../validation.md#performance-of-the-domain-decomposition-cuda-nvidia-a100)).

A negative value is an error at once. More than one domain, or a 0, needs the plugin built with MPI
(`-DOPENMM_LBM_MPI=ON`, [installation](installation.md)); the product must be the number of MPI ranks, and an axis
cannot have more domains than nodes; otherwise creating the Context raises an error. The decomposition is fixed when
the Context is created. Every platform decomposes the fluid, the walls, the open faces and the coupling of the
particles, each rank on the CUDA, OpenCL and HIP platforms on its own GPU
([theory](../theory.md#8-domain-decomposition-implemented-on-all-platforms)). With more than one domain
`createCheckpoint()` and `loadCheckpoint()` raise an error: save and load with `saveCheckpointFile()` and
`loadCheckpointFile()`, or `openmmlbm.saveCheckpoint()` and `openmmlbm.loadCheckpoint()` ([restart](restart.md)).

To give each rank its own GPU, launch with one GPU per task (`srun --gpus-per-task=1`: every task then sees its GPU
as device 0) or let every task see all the GPUs of its node and set the platform property `DeviceIndex` to
`str(openmmlbm.mpiLocalRank())`. With coupled particles the CUDA and HIP platforms need the property
`DeterministicForces` set to `"true"`, so that every rank computes the same forces on its copies of the particles.
[Running on several GPUs](parallel.md) has a complete script and job scripts.

On several nodes, `mpirun` of Open MPI passes to the processes of the other nodes only the environment variables
named with `-x`, with their values in the environment where `mpirun` runs: set up the environment in the job script
first (modules, `conda activate`, exports), then pass it (for example `-x PATH -x LD_LIBRARY_PATH -x PYTHONPATH`, and
for OpenCL the variables of its loader, such as `OCL_ICD_VENDORS`).

On the CUDA platform, when the MPI library of every rank can read the memory of the GPU (CUDA-aware MPI, detected
with `MPIX_Query_cuda_support()` of Open MPI), the populations exchanged between the ranks of the same node go from
GPU to GPU (over NVLink where the GPUs have it); those between nodes always go through the host, which was faster.
With other MPI libraries, and on OpenCL and HIP, all of them go through the host. Only the first Context of each
process exchanges from GPU to GPU (the MPI library binds these transfers to its CUDA context); the environment
variable `OPENMM_LBM_DEVICE_MPI=0` makes every Context go through the host. Measured times per step are in
[validation.md](../validation.md#performance-of-the-domain-decomposition-cuda-nvidia-a100); the script
`devtools/benchmark_decomposition.py` measures them on another machine. Every rank computes all the forces of OpenMM
on all the particles, so the decomposition divides the time of the fluid only: it pays where the fluid takes most of
the time of a step.
`getFluidFields()`, `getFluidState()` and `setFluidState()` work on the domain of each rank, or gather the whole
lattice on rank 0 ([reading and writing the fluid](#reading-and-writing-the-fluid-of-a-context)).
Some calls are collective with more than one domain and must be made by every rank, or the run waits forever: the
creation of the Context; with coupled particles every evaluation of the forces, `getState(getForces=True)` and also
`getState(getEnergy=True)`, since the `VerletIntegrator` needs the forces for the kinetic energy; `getWallForce()`,
`getFluidMachNumber()`, `setFluidState()`, the calls with `gather`, `saveCheckpointFile()`, `loadCheckpointFile()`
and `writeFluidFile()`. Every rank must also have the reporters that make these calls: OpenMM's `StateDataReporter` with energies or
the temperature and `CheckpointReporter`, `LBMVTKReporter`, `LBMCheckpointReporter`, and `LBMTemperatureReporter`
with the explicit drag (it asks the State for the forces). Give such a reporter a file only on rank 0 (for example
`os.devnull` on the other ranks); [running on several GPUs](parallel.md) has an example.

The particles are replicated: every rank builds the same System and integrates all the particles, and the copies must
stay identical. Set positions and velocities in the same way on every rank (velocities drawn at random need a fixed
seed, `setVelocitiesToTemperature(T, seed)`); the plugin compares the copies at the first step and then with the
period of the Mach number check (`setMachCheckFrequency()`), and stops with an error if they differ
(`setParticleCopiesCheck()`, below). With more than one domain the System cannot contain an
`AndersenThermostat` or a Monte Carlo barostat, and every rank must use the same platform and precision.

`LBMForce.isMPIAvailable()` says whether the plugin was built with MPI. `openmmlbm.mpiRank()`, `openmmlbm.mpiSize()`
and `openmmlbm.mpiLocalRank()` (also `LBMForce.getMPIRank()`, `getMPISize()`, `getMPILocalRank()`) give the rank of
the process, the number of ranks and the rank among the processes on the same node, to print from one rank or to
choose the GPU; without MPI they return 0, 1 and 0. The first call initializes MPI if the program has not done it.

MPI initialized by the plugin is finalized when the program ends. In Python the `openmmlbm` module does it as soon as
the script ends (a function registered with `atexit`), before the objects of the script are deleted. The order
matters: the MPI library (UCX, under Open MPI) registers the host memory of the exchanges between nodes in the CUDA
context of the Context, which OpenMM destroys with the Context, and finalizing MPI after that made UCX print hundreds
of errors (`cudaHostUnregister() failed`, `failed to dereg from md[3]=cuda_cpy`) at the end of every run on several
nodes. A C++ program, or a script that initialized MPI itself (for example with mpi4py), avoids them by finalizing
MPI while its Contexts still exist.

An exception that stops the script on one rank only would leave the other ranks waiting forever in the next
communication. When MPI runs with more than one rank, the `openmmlbm` module therefore prints an uncaught exception
and then aborts every rank (`LBMForce.abortMPI()`, which calls `MPI_Abort`), as `python -m mpi4py` does; it installs
this as `sys.excepthook` when it is imported. With one process, or without MPI, nothing changes.

```python
force.setDomainDecomposition(1, 1, 1)
px, py, pz = force.getDomainDecomposition()
print(LBMForce.getMPIRank(), LBMForce.getMPISize())   # 0 1 in one process
```

### `setParticleCopiesCheck(check)`, `getParticleCopiesCheck()`

With more than one domain, whether the copies of the particles are compared over
the MPI ranks; `True` by default. A check computes a hash of the positions and velocities of all the particles, about
7 ns per particle (0.7 ms for $`10^5`$ particles on one core), and compares it over the ranks with one small
`MPI_Allreduce`; at the default period of 100 steps it costs well under 1% of a step. Turn it off only to time runs
whose copies are known to be identical, since copies that differ give wrong results without any other sign. With one
domain it does nothing. It is serialized with the force.

### `setDensityHaloExchange(exchange)`, `setVelocityHaloExchange(exchange)`

Whether the density, and the velocity, of the halo of each domain is exchanged:
the layer one node thick around the domain, edges and corners included, whose nodes belong to the neighbouring ranks.
When it is on, every rank receives at the end of every step the fields of its halo from their owners, so that
`getFluidFields(context, halo=True)` returns them, for example to compute gradients on the domain of the rank without
other communication. Both are off by default: with either or both on, every rank sends one message to every
neighbouring rank per step. With one
domain nothing is exchanged, and the halo comes from the nodes of the lattice across the periodic boundaries. They are
fixed when the Context is created (`getDensityHaloExchange()`, `getVelocityHaloExchange()`) and serialized with the
force.

## Fluid properties

### `setFluidDensity(density)`, `getFluidDensity()`

Mass density of the fluid at rest, in Da/nm³. The default 602.214 Da/nm³ is water (1 g/cm³). The density must be
positive. It sets the mass of a lattice cell, $`m_c = \text{density}\times\Delta x^3`$, and scales the densities
returned by `getFluidFields()`. A density in g/cm³ must be multiplied by `unit.AVOGADRO_CONSTANT_NA` (see
[units](getting_started.md#units)); without it the method raises `TypeError`.

### `setKinematicViscosity(viscosity)`, `getKinematicViscosity()`

Kinematic viscosity $`\nu`$ of the fluid, in nm²/ps: the physical value, which the plugin converts to lattice units.
The default 1.0035 nm²/ps is water at 20 °C; water is 0.893 nm²/ps at 25 °C and 0.696 nm²/ps at 37 °C. It must be
positive. With the lattice spacing $`\Delta x`$ and the time step $`\Delta t`$ it fixes the relaxation time
$`\tau = 3\nu\Delta t/\Delta x^2 + \tfrac12`$; a warning is printed if $`\tau`$ is outside [0.505, 2] (see
[relaxation time](lattice.md#relaxation-time)). The viscosity is the input for the fluid: there is no setter for
$`\tau`$, which `getLatticeParametersInContext()` returns. To bring $`\tau`$ into its range,
change $`\Delta x`$ or $`\Delta t`$ and keep the viscosity of the fluid you simulate.

## Driving and initial state

### `setBodyAcceleration(acceleration)`, `getBodyAcceleration()`

Uniform acceleration $`\mathbf g`$ applied to the fluid, as a `Vec3` in nm/ps². Every fluid node receives the
force density $`\rho\mathbf g`$, where $`\rho`$ is the local density; this is the usual way to drive a pressure-driven
flow in a periodic channel. The default is zero. To keep the momentum that it gives to the fluid,
disable the [removal of the fluid momentum](#removal-of-the-fluid-momentum).

```python
force.setBodyAcceleration(mm.Vec3(0.02, 0, 0))     # nm/ps^2 along x
```

### `setInitialFluidVelocity(velocity)`, `getInitialFluidVelocity()`

Uniform velocity of the fluid when the Context is created, as a `Vec3` in nm/ps. The fluid starts at
equilibrium with this velocity and the density set by `setFluidDensity()`. The default is zero. It has
no effect on an existing Context.

## Removal of the fluid momentum

### `setFluidMomentumRemovalFrequency(frequency)`, `getFluidMomentumRemovalFrequency()`

Every `frequency` lattice steps, the centre-of-mass velocity of the fluid is subtracted from every
fluid node, so that the total momentum of the fluid becomes zero. The default 1 removes it at every
step; 0 never removes it. The value must not be negative. Steps are numbered by the step count of the
Context, which checkpoints restore; see [removal of the fluid momentum](lattice.md#removal-of-the-fluid-momentum).

Use 0 for flows driven by `setBodyAcceleration()`.

## Stability checks

### `setMachCheckFrequency(frequency)`, `getMachCheckFrequency()`

Every `frequency` lattice steps the plugin computes the largest Mach number of the fluid,
$`\mathrm{Ma} = \max\lvert\mathbf j/\rho\rvert/c_s`$ over the fluid nodes. If it exceeds the limit, the step raises an
exception that reports the value and the step. The default is 100; 0 disables the check. The value must not be
negative. Steps are numbered by the step count of the Context, as for the momentum removal.

### `setMachNumberLimit(limit)`, `getMachNumberLimit()`

Largest Mach number allowed by the check. The default 0.3 is the usual limit of the weakly
compressible regime. It must be positive.

See [Mach number and stability](lattice.md#mach-number-and-stability).

## Solid nodes

### `setSolidNodes(nodes)`, `getSolidNodes()`

Lattice nodes that are solid walls, as a sequence of node indices $`i + n_x(j + n_y k)`$: a Python list, a
range or a NumPy array of integers. The fluid does not occupy them, and does not slip on them (no-slip
walls). With the default wall scheme a population of the fluid that streams into a solid node is sent back
to the node it came from (halfway bounce-back): the wall lies halfway between a solid node and its fluid
neighbours. See [`setWallScheme()`](#setwallschemescheme-getwallscheme) for the other choice.

- The default is an empty list: the whole lattice is fluid.
- Indices must be in range and must not repeat, and at least one node must be fluid. The order does not
  matter.
- Solid nodes hold no fluid: `getFluidFields()` returns zero density and zero velocity there. They do
  not enter the removal of the fluid momentum or the Mach number.
- Solid nodes are supported on every platform, and coupled particles are reflected at the walls on every
  platform.

`getSolidNodes()` returns the list of indices.

```python
import numpy as np

nx, ny, nz = force.getGridSize()
k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
index = i + nx*(j + ny*k)
force.setSolidNodes(index[(j == 0) | (j == ny - 1)])     # walls on the planes j = 0 and j = ny-1
```

### `setWallScheme(scheme)`, `getWallScheme()`

How the fluid meets the solid nodes: `LBMForce.BounceBack` (the default) or `LBMForce.Regularized`. Both
give no-slip walls, accurate to second order in the lattice spacing, and conserve the mass of the fluid.

| | `BounceBack` | `Regularized` |
|---|---|---|
| how | a population sent towards a solid node comes back to its node, reversed | the fluid node next to the wall rebuilds the populations that come from the solid nodes, as those of fluid at rest on the solid node |
| where the wall is | halfway between the solid node and the first fluid node | on the solid nodes |
| channel between the solid planes $`j = 0`$ and $`j = n_y - 1`$ | walls at $`y = \Delta x/2`$ and $`(n_y - 3/2)\Delta x`$ | walls at $`y = 0`$ and $`(n_y - 1)\Delta x`$ |
| exact Poiseuille flow at | $`\tau = 7/8`$ | $`\tau = 1`$ |
| with fluid fluctuations | exact thermal equilibrium next to the wall within the linearized model: the wall returns the fluctuations it receives and adds no noise of its own ([theory.md](../theory.md#7-fluctuating-fluid-implemented-on-all-platforms), Walls) | exact thermal equilibrium next to the wall within the linearized model for $`0.586 \le \tau \le 3.41`$ (version 0.5.0; before, the momentum along the wall of the first node was 3 to 5% low) |
| platforms | all | all |

If you do not know which one to use, keep the default. The `Regularized` scheme is the thread-safe boundary
condition of M. Lauricella et al., Phys. Fluids 37, 072111 (2025), appendix. The theory and the exact solutions are
in [theory.md](../theory.md#solid-nodes-and-walls). It is fixed when the Context is created.

```python
force.setWallScheme(LBMForce.Regularized)
print(force.getWallScheme() == LBMForce.Regularized)
```

Output:

```
True
```

### `getWallForce(context)`

Returns the momentum transferred to the walls (the solid nodes) during the last lattice step, divided by the
duration of the step, as a `Vec3` in kJ/mol/nm: the force that the fluid and the coupled particles exert on the
walls. The momentum is transferred by:
- the fluid, through bounce-back (momentum exchange method of Ladd,
  [theory.md](../theory.md#solid-nodes-and-walls)) or, with `Regularized` walls, as the momentum of the
  populations that stream into the solid nodes minus the momentum that the walls put into their fluid nodes
  when they rebuild them;
- the coupled particles: the reactions of their coupling forces assigned to solid nodes, also through the
  interpolation stencils, and the momentum $`2m\mathbf v`$ of the particles reflected at the walls. The fluid nodes
  next to the walls are fluid nodes like the others: the reaction there stays in the fluid.

It is zero before the first step and without solid nodes. The walls are fixed and have no momentum of their own: the
force closes the momentum balance of particles and fluid. With the removal of the fluid momentum off, in each step
the momentum of particles and fluid changes by the impulse exchanged with the outside (the body force, the other
forces of the System whose sum on the particles is not zero, the changes of the velocities made by a thermostat)
minus `getWallForce()` times the time step, and minus the momentum that leaves through open faces, which is not
counted ([theory.md](../theory.md#solid-nodes-and-walls)). In a steady flow driven by a body acceleration
$`\mathbf g`$, without coupled particles, it equals $`\mathbf g`$ times the mass of the fluid. It is the total over
all solid nodes: the force on each wall separately is not available. It does not advance the fluid.

## Open faces

By default the fluid fills a periodic box: what leaves through a face comes back through the opposite face.
An **open face** instead holds the fluid on it at a velocity or at a density that you choose. With open faces
you can build inlets and outlets, moving plates and flows driven by a pressure difference, on every platform.
The theory is in
[theory.md](../theory.md#open-faces), and two complete scripts are in the examples:
[Couette flow](examples.md#couette-flow-between-two-open-faces) and
[flow in a duct](examples.md#flow-in-a-duct-driven-by-a-pressure-difference).

**Step by step.**

1. **Choose the faces.** The six faces of the box are `LBMForce.XMin` (the face $`x = 0`$), `LBMForce.XMax` (the
   face at the end of the box along x), `YMin`, `YMax`, `ZMin` and `ZMax`. The two faces of the same axis
   must be both periodic or both open: you cannot open `YMin` alone.
2. **Choose the type of each open face** with `setFaceBoundary(face, type)`:
   - `LBMForce.Velocity`: the fluid beyond the face moves with the velocity of `setFaceVelocity(face, velocity)`
     (default zero). A velocity across the face is an inlet or an outlet with a given flow; a velocity
     along the face is a moving plate; zero is a wall at rest.
   - `LBMForce.Density`: the fluid beyond the face has the density of `setFaceDensity(face, density)`. The density is
     the pressure: $`p = c_s^2\rho`$ with $`c_s^2 = \Delta x^2/(3\Delta t^2)`$. The default, 0, means the density of
     the fluid at rest (`setFluidDensity()`). The velocity across the face is filtered in time, half the value that
     the arriving fluid gives and half that of the face node at the start of the step (the velocity of
     `getFluidFields()`): this damps a spurious oscillation from one node to the next and from one step to the next,
     and does not change steady flows ([theory, Time filter of the Density faces](../theory.md#open-faces)). Not with
     fluid fluctuations: with `setFluidFluctuations(True)` a `Density` face is an error (version 0.5.0, see
     Fluctuating fluid below); use a `DensityVelocity` face.
   - `LBMForce.DensityVelocity` (version 0.5.0): the fluid beyond the face has both the density of
     `setFaceDensity(face, density)` and the velocity of `setFaceVelocity(face, velocity)`: a reservoir. The face
     sets the fluid that enters the box, not the fluid on its nodes. When the two values agree with the flow inside
     (for example the same density and velocity on both faces of an axis, or a Couette flow), they hold one node
     beyond the face as on the other faces; when they do not, the flow inside decides (an inlet at a density
     higher than that of a `Density` outlet gives a faster uniform flow at the density of the outlet;
     [theory](../theory.md#open-faces)).
3. **Switch off the removal of the fluid momentum**: `setFluidMomentumRemovalFrequency(0)`. With open faces
   the fluid exchanges momentum with the outside, and the plugin refuses to create the Context otherwise.
4. **Create the Context and run.** The velocities and densities of the faces can be changed during the run
   with `updateParametersInContext()`; the types cannot.

Each face has its own velocity (a vector) and its own density (a number): six faces, six vectors and six
numbers, independent.

```python
# A flow along y: inlet at y = 0 with 0.1 nm/ps, outlet at the end of the box at the density of the fluid.
force.setFaceBoundary(LBMForce.YMin, LBMForce.Velocity)
force.setFaceBoundary(LBMForce.YMax, LBMForce.Density)
force.setFaceVelocity(LBMForce.YMin, mm.Vec3(0, 0.1, 0)*unit.nanometer/unit.picosecond)
force.setFluidMomentumRemovalFrequency(0)
print(force.getFaceBoundary(LBMForce.YMin) == LBMForce.Velocity, force.getFaceVelocity(LBMForce.YMin))
```

Output:

```
True Vec3(x=0.0, y=0.1, z=0.0) nm/ps
```

**What to know.**

- **Where the face is.** The nodes of the face, for `ZMin` the nodes $`k = 0`$ and for `ZMax` the nodes
  $`k = n_z - 1`$, are ordinary fluid nodes. The populations that come from beyond the face are those of fluid with
  the velocity of a `Velocity` face, the density of a `Density` face, or both for a `DensityVelocity` face, placed
  one node outside the box: the velocity or the density of the face holds there, at $`k = -1`$ and $`k = n_z`$. A Couette flow between two
  `Velocity` faces is $`u(k) = U(k + 1)/(n_z + 1)`$. The grid needs at least 3 nodes along an open axis.
- **Edges and corners.** A node on several open faces takes the velocity of its first face that sets one
  (`Velocity` or `DensityVelocity`) in the order XMin, XMax, YMin, YMax, ZMin, ZMax, and also its density if it is
  a `DensityVelocity` face; if all its faces are `Density` faces, it takes the density of the first one and the
  velocity zero. A face node next to a solid node with `Regularized` walls is a wall.
- **Walls and faces together** are fine: for example solid walls around a duct and open faces at its ends.
  Bounce-back is never applied across an open face.
- **The body acceleration** (`setBodyAcceleration()`) still acts on all the fluid.
- **Particles** still live in OpenMM's periodic box: a particle that crosses an open face reappears on the
  opposite side, and it is coupled to the fluid there. With the nearest node this happens at the plane of the face,
  half a node beyond the last node; with an interpolation stencil the coordinate is folded into the box first, so a
  particle between the first face and the first node is already coupled to the last nodes of the opposite face. The
  faces neither reflect the particles nor push them back.
  Keep coupled particles away from the open faces, with a box large enough or with a repulsive wall potential (below).
  With an interpolation stencil the stencil stops at the last nodes
  ([interpolation.md](interpolation.md#4-what-the-plugin-does-with-the-weights)).
- **Fluctuating fluid.** `Density` faces cannot be used with fluid fluctuations: since version 0.5.0 they are an
  error when the Context is created. Next to them the fluid was not at equilibrium: its velocity across the face
  fluctuated more than at the set temperature (+55% on the plane of the face, +6% on the next plane, about +1% four
  planes in), the mean velocity of the planes next to the face was far above equilibrium, and coupled particles were
  up to 8% hotter within four nodes ([validation](../validation.md), Interpolation stencils, Temperature near open
  faces; [theory](../theory.md#7-fluctuating-fluid-implemented-on-all-platforms), section 7, for the reason). Use
  `DensityVelocity` faces: near a `DensityVelocity` face at rest the particles keep the set temperature, and the
  fluid next to it is at equilibrium (for $`0.586 \le \tau \le 3.41`$). `Velocity` faces can be used too: on the plane
  of a `Velocity` face the velocity across the face is the imposed one, the density of that plane fluctuates more than
  at equilibrium, and coupled particles near the face keep the set temperature.
- **Mass** is not conserved with open faces (fluid enters and leaves), and `getWallForce()` counts only the
  solid walls, not the open faces.
- **Keep the flow slow and the density differences small**: a few percent at most, so that the fluid stays
  nearly incompressible and the Mach number low.
- **Inlets.** Prefer a `Velocity` inlet with a `Density` outlet. A `Density` face through which the fluid enters can
  become unstable at small $`\tau`$: with a difference of density of 1% it was stable at $`\tau \ge 0.6`$ and
  unstable at $`\tau \le 0.55`$ ([theory](../theory.md#open-faces)).
- **Next to the faces** the flow enters and leaves, so in a duct driven by two `Density` faces the pressure
  gradient in the middle is somewhat larger than the difference of the faces divided by the length.

### `setFaceBoundary(face, type)`, `getFaceBoundary(face)`

The type of a face: `LBMForce.Periodic` (default), `LBMForce.Velocity`, `LBMForce.Density` or
`LBMForce.DensityVelocity`. Fixed when the Context is created. `Density` faces cannot be used with fluid
fluctuations ([open faces](#open-faces)).

### `setFaceVelocity(face, velocity)`, `getFaceVelocity(face)`

The velocity of the fluid beyond a `Velocity` or `DensityVelocity` face, a `Vec3` in nm/ps; default zero. It can be changed in a
Context with `updateParametersInContext()`. Ignored on the other faces.

### `setFaceDensity(face, density)`, `getFaceDensity(face)`

The density of the fluid beyond a `Density` or `DensityVelocity` face, in Da/nm³; the default, 0, means the
density of the fluid at rest. It can be changed in a Context with `updateParametersInContext()`. Ignored on the other faces.

### A wall potential for the particles

The plugin does not act on the particles at the open faces, and at the walls it only reverses the velocity of the
coupled particles that enter a solid node ([coupled particles](#coupled-particles)). To keep particles away from a
pair of faces or walls perpendicular to z, add a repulsive potential of OpenMM to the System, before the `LBMForce`
(with the centred drag the `LBMForce` must be the last force). With $`d`$ the distance of a particle from a plane:

- WCA, impenetrable: $`U(d) = 4\varepsilon[(\sigma/d)^{12} - (\sigma/d)^6] + \varepsilon`$ for
  $`d < 2^{1/6}\sigma`$, zero beyond;
- Hertz, soft: $`U(d) = \varepsilon\,\max(0, 1 - d/\sigma)^{5/2}`$, at most $`\varepsilon`$, so a particle pushed
  hard can still cross.

Two open faces along z lie at $`z = -\Delta x/2`$ and $`(n_z - 1/2)\Delta x`$ (with an interpolation stencil keep
the particles also beyond $`z = 0`$, see Particles above); bounce-back walls on the solid plane
$`k = 0`$ of a periodic lattice at $`z = \Delta x/2`$ and $`(n_z - 1/2)\Delta x`$. The coordinate is first folded into
one period of the box, so that the potential is the same for every periodic image of the particle, which the GPU
platforms may keep instead of the coordinate given to the Context. For the two faces of an 8-node lattice:

```python
dx, nz = 0.5, 8
wall = mm.CustomExternalForce(
    'step(rc - d1)*(4*eps*((sig/d1)^12 - (sig/d1)^6) + eps) + step(rc - d2)*(4*eps*((sig/d2)^12 - (sig/d2)^6) + eps);'
    'd1 = s - zlow; d2 = zhigh - s; s = z - Lz*floor((z - zlow)/Lz)')
for name, value in (('eps', 2.5), ('sig', 0.5), ('rc', 2**(1/6)*0.5), ('zlow', -dx/2), ('zhigh', (nz - 0.5)*dx),
                    ('Lz', nz*dx)):
    wall.addGlobalParameter(name, value)        # kJ/mol and nm
for i in range(system.getNumParticles()):
    wall.addParticle(i, [])
# then system.addForce(wall), before system.addForce(force)
```

`examples/cocomo/shear.py` (two moving faces), `examples/cocomo/poiseuille.py` (bounce-back walls) and
`examples/opep/main.py` (with `--flow couette` or `--flow poiseuille`) have it as `--wall-potential wca|hertz`, with
`--wall-epsilon` and `--wall-sigma`; the function `wall_potential()` of `examples/fluid/flow.py`, which they share,
also folds the coordinate correctly when the two planes do not touch across the periodic boundary, as with the
walls.

## Coupled particles

Each coupled particle feels a friction force $`-\gamma m(\mathbf v - \mathbf u)`$ relative to the fluid velocity
$`\mathbf u`$ at the nearest lattice node (or interpolated from the nodes around it, with an
[interpolation stencil](#setinterpolationstencilstencil-getinterpolationstencil)), plus a random force at the given
temperature, and the fluid at that node (or at those nodes, with the same weights) receives the opposite force (Euler-Maruyama random force, with the explicit or the centred drag of
[`setDragScheme()`](#setdragschemescheme-getdragscheme);
[theory.md](../theory.md#2-particle-fluid-coupling-implemented-on-all-platforms)), on every platform.

- **Forces between steps.** The fluid advances once per integration step. Between steps, a force
  evaluation such as `getState(getForces=True)` returns the coupling force of the next step, as OpenMM does
  for every force, without changing the fluid; the random numbers of a step are drawn once, so extra
  evaluations do not change the run. Before the first step the coupling forces are zero. The energy of the
  coupling is zero.
- **Walls.** A coupled particle whose nearest node is solid and that moves into the wall has every
  component of its velocity reversed at the start of the step. A particle that
  already moves out of the wall keeps its velocity. Uncoupled particles do not see the walls. A repulsive potential
  can keep the particles off the walls and the open faces
  ([a wall potential for the particles](#a-wall-potential-for-the-particles)).
- **Stability.** With the explicit drag (the default), in one step the drag multiplies the velocity of a particle
  relative to the fluid by $`1 - \gamma\Delta t`$. A warning is printed when $`\gamma\Delta t > 1`$, and in a fluid
  that does not respond the motion is unstable for $`\gamma\Delta t > 2`$. Since the fluid of the node responds too,
  heavy particles, or several particles at a node, can be unstable at a smaller $`\gamma\Delta t`$: a second warning
  is printed when $`\gamma\Delta t \ge 2/(1 + K_{\max} m/m_c)`$, with $`m`$ the mass of the heaviest coupled particle,
  $`m_c`$ the mass of fluid in a cell and $`K_{\max}`$ the largest self weight of the stencil (1, or 1/8 for the
  three-point stencil). Particles that share nodes can be unstable below this limit
  ([theory.md](../theory.md#2-particle-fluid-coupling-implemented-on-all-platforms), Stability of the explicit
  drag). The centred drag is stable for any friction and prints no warning.
- **Temperature.** The temperature that OpenMM reports for the System (`StateDataReporter`, the kinetic
  energy of a State) is that of the full step. With the explicit drag it is the temperature of the coupled
  particles ([temperature example](examples.md#temperature-of-coupled-particles)); with the centred drag
  the right one is that of the half step, which
  [`LBMTemperatureReporter`](#openmmlbmlbmtemperaturereporterfile-reportinterval-force) reports.

### `addParticle(particle)`

Couples the particle with index `particle` in the System to the fluid and returns its index among the
coupled particles. Its mass is taken from the System and must be positive (to keep a particle fixed, see
[particles held in place](#particles-held-in-place)). A particle can be coupled only once. Particles that are
not added (for example the atoms of a rigid wall) do not interact with the fluid.

```python
for i in range(system.getNumParticles()):
    force.addParticle(i)
```

### `getNumParticles()`, `getParticle(index)`, `setParticle(index, particle)`

Number of coupled particles; System index of the coupled particle `index`; change it.

### Particles held in place

To hold particles in place, for example the beads that tie a protein to a membrane, keep them coupled and add a
harmonic restraint of OpenMM on their positions, before the `LBMForce` (with the centred drag the `LBMForce` must be
the last force). An anchored particle exchanges with the fluid the friction force
$`-\gamma m(\mathbf v - \mathbf u)`$ with $`\mathbf v \approx 0`$: it holds the fluid like a fixed point, and the restraint takes up the force. The constant
$`k`$ only sets how far the particle moves from its anchor: $`\sqrt{k_BT/k}`$ along each axis, 0.016 nm for
$`k = 10^4`$ kJ/mol/nm² at 310 K. The period of the oscillation, $`2\pi\sqrt{m/k}`$ (0.6 ps for 100 Da), must be
many time steps long. `periodicdistance` gives the same energy for every periodic image of the particle: the GPU
platforms may keep a particle at another image of the coordinate given to the Context.

```python
anchors = [0]                                       # the particles to hold
positions = np.array([[1.0, 1.0, 1.0]])             # the starting positions of the System, in nm
restraint = mm.CustomExternalForce('0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2')
restraint.addGlobalParameter('k', 1.0e4)            # kJ/mol/nm^2
for name in ('x0', 'y0', 'z0'):
    restraint.addPerParticleParameter(name)
for i in anchors:
    restraint.addParticle(i, list(positions[i]))    # the anchor, in nm
# then system.addForce(restraint), before system.addForce(force)
```

A zero mass does not do the same. OpenMM integrators never move a massless particle, but the plugin cannot couple it
(`coupled particles must have a positive mass`). Left out of the `LBMForce`, such a particle stays fixed and the
fluid flows through it.

### `setCouplingScheme(scheme)`, `getCouplingScheme()`

Scheme of the coupling:
- `LBMForce.EulerMaruyama`, the default: friction and random force at the temperature of
  `setTemperature()`;
- `LBMForce.NVE`: friction only, without random force whatever the temperature, so particles and fluid
  exchange momentum through the drag with no thermostat other than the fluctuations of the fluid, when they are
  switched on.

To run without noise, set the temperature to 0 rather than choosing `NVE`: at 0 K the Euler-Maruyama scheme has
no random force and the fluid no fluctuations, the drag stays, and the run is the same as with `NVE` without fluid
fluctuations, bit for bit.
`NVE` is for particles without random force in a fluid that fluctuates at a temperature above zero.

With both schemes the coupling neither creates nor removes momentum: with the removal of the fluid momentum switched
off (`setFluidMomentumRemovalFrequency(0)`), the momentum of particles and fluid is constant without walls, body
force, external forces on the particles and open faces, and with walls it changes by the momentum transferred to them
([`getWallForce()`](#getwallforcecontext)). The kinetic energy is dissipated by the drag and by the viscosity of the
fluid ([theory.md](../theory.md#2-particle-fluid-coupling-implemented-on-all-platforms)).
The scheme is saved with the force by `XmlSerializer`. It can be changed in a Context with
`updateParametersInContext()`.

```python
force.setCouplingScheme(LBMForce.NVE)
```

### `setDragScheme(scheme)`, `getDragScheme()`

Time discretization of the drag
([theory.md](../theory.md#2-particle-fluid-coupling-implemented-on-all-platforms), Drag schemes):
- `LBMForce.Explicit`, the default: the drag compares the velocity of the particle half a step before the force with
  that of the fluid before the force. The temperature that `StateDataReporter` reports is right. The velocity of a
  particle relative to the fluid changes sign at every step for $`\gamma\Delta t > 1`$, and in a fluid that does not
  respond it grows without bound for $`\gamma\Delta t > 2`$. Heavy particles, or several particles at a node, can be
  unstable already for $`\gamma\Delta t \ge 2/(1 + K_{\max} m/m_c)`$, where a warning is printed.
- `LBMForce.Centered`: the drag compares the velocities of particle and fluid at the time of the force, and
  is solved exactly for all the particles of a node. It is stable for any friction. The velocities of the
  State have the right temperature, while `StateDataReporter` reports a lower one; use
  [`LBMTemperatureReporter`](#openmmlbmlbmtemperaturereporterfile-reportinterval-force). `LBMForce` must be the
  last force of the System, and the System must not contain virtual sites. It runs on every platform, and
  costs a few percent more than the explicit drag on a GPU.

The drag scheme is fixed when the Context is created and saved with the force by `XmlSerializer`; a
checkpoint can only be loaded in a Context with the same drag scheme.

```python
force.setDragScheme(LBMForce.Centered)      # then system.addForce(force), after all the other forces
```

### `setInterpolationStencil(stencil)`, `getInterpolationStencil()`

Version 0.5.0. How the drag takes the fluid velocity at a coupled particle
([theory.md](../theory.md#9-interpolation-stencils-implemented-on-all-platforms)):
- `LBMForce.NearestNode`, the default: the velocity of the nearest node, which receives the whole reaction.
- `LBMForce.Trilinear` ($`2^3`$ nodes), `LBMForce.ThreePoint` ($`3^3`$ nodes, the kernel of Roma, Peskin and
  Berger) and `LBMForce.Keys` ($`4^3`$ nodes, cubic convolution): the velocity interpolated from the nodes around
  the particle; the nodes receive the reaction with the same weights, so the momentum is conserved exactly. A solid
  node of the stencil counts as a wall at rest: zero velocity, and its share of the reaction goes to the wall.

The stencils other than `NearestNode` work with both drag schemes on every platform, with periodic and open
faces, with one domain and with the domain decomposition. Along an axis with open faces a stencil stops at the last
nodes, which take the weights of the nodes beyond the faces: momentum is conserved, but a linear flow is no longer
interpolated exactly in the last cells, so keep coupled particles a few nodes away from open faces
([interpolation.md](interpolation.md#4-what-the-plugin-does-with-the-weights)). With the centred drag
the particles whose stencils share nodes are solved together by conjugate gradients. The stencil is fixed when the Context is
created and saved with the force by `XmlSerializer`; a checkpoint can only be loaded in a Context with the same
stencil. With the centred drag and fluid fluctuations the coupled particles have the set temperature with every
stencil; with the explicit drag they are too hot, as with the nearest node, but less, by about the self weight of the
stencil averaged over a cell (8/27, 1/8 and 0.540; [validation.md](../validation.md#interpolation-stencils-teststestlbmstencilsh-all-platforms)).

```python
force.setInterpolationStencil(LBMForce.ThreePoint)
```

### `openmmlbm.LBMTemperatureReporter(file, reportInterval, force)`

A reporter for `openmm.app.Simulation` that writes, every `reportInterval` steps, the step, the time (ps) and the
temperature (K) of the particles coupled to `force`, with three degrees of freedom per particle. It uses the
velocity that has the right temperature for the drag scheme of the force: the full-step velocity
$`\mathbf v + \Delta t\,\mathbf F/(2m)`$ with the explicit drag (the same temperature as `StateDataReporter`), the
velocity of the State with the centred drag. `file` is a path or an open file such as `sys.stdout`; the header is
written only at the start of a file, so that a file opened for appending (`open(path, 'a')`, for a restart) is
continued. With the domain
decomposition and the explicit drag the reporter asks the State for the forces, which every rank must do together:
add it on every rank, with the file only on rank 0 (`os.devnull` on the others).

```python
from openmmlbm import LBMTemperatureReporter
reporter = LBMTemperatureReporter('temperature.txt', 1000, force)
# simulation.reporters.append(reporter)
```

### `openmmlbm.LBMVTKReporter(prefix, reportInterval, force)`

A reporter for `openmm.app.Simulation` that writes, every `reportInterval` steps, the fluid of `force` and the particles
of the System in VTK files, which ParaView and VisIt read. Everything is in OpenMM units (positions in nm, while a DCD
file of OpenMM has them in Å, see [Units](getting_started.md#units)), and the files of one report have the step in their
name, written with 10 digits (for example `run_density_0000001000.vti`):

| File | Content |
|---|---|
| `<prefix>_density_<step>.vti` | the density of the fluid in Da/nm³ (VTK XML ImageData): point $`(i, j, k)`$ is the node at $`(i\Delta x, j\Delta x, k\Delta x)`$, in nm |
| `<prefix>_velocity_<step>.vti` | the velocity of the fluid in nm/ps, on the same points |
| `<prefix>_particles_<step>.vtp` | the particles (VTK XML PolyData): positions in nm, `velocity` in nm/ps (the velocities of the State, at the half step), `mass` in Da, `index` in the System, and `coupled`, 1 for the particles coupled to the fluid and 0 for the others |
| `<prefix>.pvd` | the list of the files written, with their times in ps: open it in ParaView to load the whole series |

The density and the velocity are those that [`getFluidFields()`](#getfluidfieldscontext-gatherfalse-halofalse)
returns; with solid nodes both files also have `solid`, 1 for a solid node and 0 for a fluid one, so that each one
can be opened alone. Each file records its units: a comment at the top of the file and, in the field data, the string
array `units`, one line per array (for example `density: Da/nm^3`), which ParaView shows in its Information panel.

Optional arguments: `density=False`, `velocity=False` or `particles=False` to leave one of the three out (`fluid=False`
leaves out both fields of the fluid); `double=True` to write in double precision (the default is single precision,
which halves the size); `wrap=False` to keep the positions as they are, instead of wrapping each molecule into the
periodic box (as `getState(enforcePeriodicBox=True)` does) so that the particles overlay the lattice; `append=True`,
for a run continued from a checkpoint, to keep the files already listed in `<prefix>.pvd`. The numbers are binary
(raw appended data, little endian). Writing the files neither advances the fluid nor draws random numbers, so it does
not change the run. In single precision the density takes 4 bytes per node and the velocity 12 (1 MB and 3 MB for
$`64^3`$ nodes).

With more than one domain ([decomposition](#setdomaindecompositionpx-py-pz-getdomaindecomposition)) every rank must
have the reporter, as for any collective call: the files of the fluid are single files of the whole lattice, the same
as with one domain, written together by all the ranks, each one the nodes of its domain at their place in the file
(MPI-IO, through [`writeFluidFile()`](#writefluidfilecontext-file-head-tail-arrays-doubleprecision)); rank 0 writes
the head and the tail of the XML, the particles (every rank has all of them) and the list. Nothing is gathered on one
rank.

```python
from openmmlbm import LBMVTKReporter
reporter = LBMVTKReporter('run', 1000, force)
# simulation.reporters.append(reporter)
```

### `setFluidFluctuations(fluctuations)`, `getFluidFluctuations()`

Whether the fluid has thermal fluctuations of its own, at the temperature of
[`setTemperature()`](#settemperaturetemperature-gettemperature). The default is `False`: the fluid receives thermal
energy only from the reaction to the random forces on the coupled particles
([limitations](README.md#limitations-of-the-model)). With `True`, every collision adds to the populations of each
node a random part that conserves its mass and momentum and gives the stress and the higher moments their
equilibrium fluctuations (ghost-mode filtered fluctuating lattice Boltzmann,
[theory.md](../theory.md#7-fluctuating-fluid-implemented-on-all-platforms), section 7). It works with both coupling
schemes: with `NVE` the particles have no random force and are thermalized by the fluid only. The random numbers of
the fluid come from the seed of [`setRandomNumberSeed()`](#setrandomnumberseedseed-getrandomnumberseed). It is
fixed when the Context is created. On the CUDA, OpenCL and HIP platforms the random numbers come from OpenMM's
generator, which needs 64 bytes per lattice node and 64 or 80 per boundary node (regularized walls and open faces); a step
costs about 30% to 40% more on an NVIDIA A100. The fluctuating lattice Boltzmann method holds only small fluctuations:
when the Context is created the force prints $`k_BT`$ in lattice units, $`k_BT\,\Delta t^2/(m_c\,\Delta x^2)`$, and
the thermal Mach number $`\sqrt{3k_BT}`$, and warns if $`k_BT`$ exceeds 1/3000, the largest value validated; it goes
as $`\Delta t^2/\Delta x^5`$, so a larger lattice spacing or a smaller time step makes it smaller (water at 300 K
with $`\Delta x`$ = 0.5 nm and $`\Delta t`$ = 0.01 ps: 1.3e-5;
[theory.md](../theory.md#7-fluctuating-fluid-implemented-on-all-platforms), section 7, Size of the fluctuations).
With fluid fluctuations `Density` faces are an error when the Context is created, because they do not keep the fluid
next to them at equilibrium ([open faces](#open-faces)): use `DensityVelocity` faces, or `Velocity` faces.

With the fluctuating fluid **use the centred drag**
([`setDragScheme(LBMForce.Centered)`](#setdragschemescheme-getdragscheme)) and measure the temperature with
[`LBMTemperatureReporter`](#openmmlbmlbmtemperaturereporterfile-reportinterval-force): the coupled particles then
have the set temperature, their diffusion coefficient contains the hydrodynamic contribution of the thermal flows,
and the Einstein relation holds. With the explicit drag the particles are too hot, by about
$`\gamma\Delta t\,m/(2m_c)`$, and a warning on stderr says so when the Context is created (with the `EulerMaruyama`
scheme at a temperature and friction above zero) (measured: 14% for beads
of 100 Da with friction 10/ps and $`\Delta t = 0.02`$ ps, 56% for beads of 1000 Da with friction 10/ps and
$`\Delta t = 0.01`$ ps; [choosing the drag](lattice.md#choosing-the-drag)). Keep $`\tau`$ at 0.505 or above: closer
to 1/2 the fluctuating fluid becomes unstable (at $`\tau \le 0.501`$ with $`k_BT = 1/3000`$ in lattice units, at
$`\tau = 0.5001`$ for water with $`\Delta x = 0.5`$ nm and $`\Delta t = 0.01`$ ps;
[theory.md](../theory.md#7-fluctuating-fluid-implemented-on-all-platforms), stability near $`\tau = 1/2`$).

```python
force.setFluidFluctuations(True)
```

### `setFriction(friction)`, `getFriction()`

Friction coefficient $`\gamma`$ of the coupling, in 1/ps. The default is 1/ps. It must not be negative.
Typical values for coarse-grained beads are 1 to 10/ps; keep $`\gamma\Delta t`$ well below 1.

### `setTemperature(temperature)`, `getTemperature()`

The temperature of the model, in K, a parameter of the force: it sets the random force on the coupled particles and,
with [fluid fluctuations](#setfluidfluctuationsfluctuations-getfluidfluctuations), the fluctuations of the fluid.
Particles and fluid share this one heat bath; there is no separate temperature of the fluid. It does not come from the
integrator: `LBMForce` requires a `VerletIntegrator`, which has no temperature, and the coupling to the fluid is the
thermostat of the coupled particles. With the `NVE` [coupling scheme](#setcouplingschemescheme-getcouplingscheme) the
particles have no random force, and the temperature sets only the fluctuations of the fluid, which then thermalize the
particles. The default is 300 K, so a script that does not set it has a random force at 300 K: set it in every script.
It must not be negative. At 0 K there is nothing stochastic, no random force and no fluctuation, and no random numbers
are drawn, but the drag stays: particles and fluid exchange momentum without a thermostat, as with `NVE`. It can be
changed in a running Context with `updateParametersInContext()`, for the particles and the fluid from the next step
(the size of the fluctuations, printed when the Context is created, is not printed again).

### `setRandomNumberSeed(seed)`, `getRandomNumberSeed()`

Seed of the random force, and of the fluctuations of the fluid when they are switched on. With 0, the
default, a different seed is chosen for every Context. Two
simulations with different seeds have different random forces. On the Reference platform the random
force has its own generator, so the same seed reproduces a simulation. On the CUDA, OpenCL and HIP
platforms it uses OpenMM's generator, which has a single seed per Context: a component that uses it with a
different seed, such as an `AndersenThermostat`, makes OpenMM stop with an error, and the two seeds must be
set equal. On a restart with the same decomposition the seed does not matter: OpenMM checkpoints contain OpenMM's generator, and
`createCheckpoint()` the generator of the Reference platform ([checkpoints](#checkpoints)).

## Reading and writing the fluid of a Context

None of these methods advances the fluid.

### `getLocalDomain(context)`

Returns `((i0, j0, k0), (ni, nj, nk))`: the first node and the number of nodes along each axis of the domain of this
MPI rank ([domain decomposition](#setdomaindecompositionpx-py-pz-getdomaindecomposition)). With one domain it is
`((0, 0, 0), (nx, ny, nz))`.

```python
(i0, j0, k0), (ni, nj, nk) = force.getLocalDomain(context)
```

### `getFluidFields(context, gather=False, halo=False)`

Returns the tuple `(density, velocity)` with the fluid at every lattice node of the domain of this MPI rank, the whole
lattice with one domain, in node order: node $`(i_0 + i, j_0 + j, k_0 + k)`$ has index $`i + n_i(j + n_j k)`$.

- `density`: a list of densities in Da/nm³, as a `Quantity`;
- `velocity`: a list of `Vec3` velocities in nm/ps, as a `Quantity`. It is the velocity of the forced fluid,
  $`\mathbf u = \mathbf j/\rho + \mathbf g\Delta t/2`$ (see [velocity of the
  fluid](lattice.md#velocity-of-the-fluid)).

Solid nodes have zero density and velocity.

```python
density, velocity = force.getFluidFields(context)
rho = np.array(density.value_in_unit(unit.dalton/unit.nanometer**3))   # shape (numNodes,)
u = np.array(velocity.value_in_unit(unit.nanometer/unit.picosecond))   # shape (numNodes, 3)
```

- `gather=True`: rank 0 receives the fields of the whole lattice, node $`(i, j, k)`$ at index $`i + n_x(j + n_y k)`$,
  and the other ranks empty lists. Every rank must call it, and it moves the whole lattice to rank 0: 32 bytes per
  node, 67 MB for $`128^3`$ nodes and 4.3 GB for $`512^3`$. Use it for tests and small lattices.
- `halo=True`: the fields of the domain with a layer one node thick around it, as an array of
  $`(n_i + 2)(n_j + 2)(n_k + 2)`$ nodes: node $`(i_0 + i, j_0 + j, k_0 + k)`$, with $`i`$ from $`-1`$ to $`n_i`$ and so
  on, has index $`(i + 1) + (n_i + 2)\,[(j + 1) + (n_j + 2)(k + 1)]`$. The layer holds the values of the neighbouring
  nodes, across the periodic boundaries too, for the fields whose halo is exchanged (`setDensityHaloExchange()`,
  `setVelocityHaloExchange()`), and NaN for the other fields and beyond the open faces. It needs no communication.

`gather` and `halo` cannot be both `True`. With one domain, `gather=True` returns the same as the default.

```python
(i0, j0, k0), (ni, nj, nk) = force.getLocalDomain(context)
density, velocity = force.getFluidFields(context, halo=True)
rho = np.array(density.value_in_unit(unit.dalton/unit.nanometer**3)).reshape(nk + 2, nj + 2, ni + 2)
# Without setDensityHaloExchange(True) the layer rho[0, :, :], rho[:, 0, :], ... holds NaN.
```

### `getFluidState(context, gather=False)`, `setFluidState(context, state, scatter=False)`

`getFluidState()` returns the complete state of the fluid as a list of 19 × numNodes numbers.
`setFluidState()` sets it in a Context with the same grid size; it accepts a list or a NumPy array.
With the domain decomposition they work on the domain of the rank, 19 numbers per node of the domain in the order of
`getFluidFields()`, and every rank must call `setFluidState()`. With `gather=True` rank 0 receives the state of the
whole lattice and the other ranks an empty list; with `scatter=True` rank 0 passes the state of the whole lattice and
the state passed by the other ranks (for example `None`) is ignored. Both are collective, and with one domain they do
what the calls without them do. The whole state of $`128^3`$ nodes takes 320 MB as an array of doubles, of $`512^3`$
nodes 20 GB; `getFluidState()` returns it as a Python list of floats, about four times larger until it is converted
to a NumPy array.
Together they save and restore the fluid, which is not part of OpenMM checkpoints. To save and continue a
whole run use the [checkpoints](#checkpoints) instead: they also keep the random numbers. Unlike checkpoints,
the fluid state does not depend on the platform: it can move a fluid from one platform to another
([restart](restart.md#moving-a-run-to-another-platform)).

The state holds, for the 19 lattice populations of each node, their deviations from the rest equilibrium,
$`f_q - w_q`$, in lattice units, stored as `[q*numNodes + node]`. A population is the value plus the weight $`w_q`$:
1/3 for $`q = 0`$, 1/18 for $`q = 1`$ to 6, 1/36 for $`q = 7`$ to 18 (see
[theory.md](../theory.md#4-storage-and-ordering-implemented)). At rest the state is zero. Treat it as opaque unless
you know the model. Saving and restoring it is exact. For large lattices the list is long: convert it at once to a
NumPy array, for example `np.array(force.getFluidState(context))`; with $`64^3`$ nodes it takes 40 MB.

### `getFluidMachNumber(context)`

Returns the largest Mach number of the fluid, $`\max\lvert\mathbf j/\rho\rvert/c_s`$ over the fluid nodes, at the
current step.

### `getLatticeParametersInContext(context)`

Returns the tuple `(dx, dt, tau)`: the lattice spacing (a `Quantity` in nm), the lattice time step
(a `Quantity` in ps) and the relaxation time (a number).

```python
dx, dt, tau = force.getLatticeParametersInContext(context)
```

## Checkpoints

OpenMM checkpoints (`Context.createCheckpoint()`) do not contain the fluid. These methods and functions save
it, with the rest of what the force needs, so that a run continues exactly. The page
[saving and continuing a simulation](restart.md) explains how to use them, step by step.

### `createCheckpoint(context)`, `loadCheckpoint(context, data)`

`createCheckpoint()` returns, as `bytes`, the part of the state of the Context that belongs to the force and that OpenMM
checkpoints miss: the populations of the fluid, the random numbers already drawn for the next step, the force on the
walls of the last step and, on the Reference platform, the state of the random number generator of the force.
`loadCheckpoint()` restores it in a Context built from the same System, on the same platform and with the same
precision. Load the OpenMM checkpoint of the same step first. In C++ they take a `std::ostream` and a `std::istream`
opened in binary mode. They hold the state of one domain: with more than one domain they raise an error, and the
checkpoints go to a file with [`saveCheckpointFile()`](#savecheckpointfilecontext-file-loadcheckpointfilecontext-file)
(or `openmmlbm.saveCheckpoint()`).

```python
data = force.createCheckpoint(context)
force.loadCheckpoint(context, data)
print(type(data).__name__, data[:8])
```

Output:

```
bytes b'LBMCKPT1'
```

Errors: a checkpoint written on another platform, in single precision loaded in mixed or double precision or the
reverse, for a different grid size,
number of coupled particles, drag scheme, interpolation stencil, wall scheme, types of the faces
(`setFaceBoundary()`) or switch of the
fluid fluctuations, by a version of the plugin with a newer checkpoint format, or data that are not a
checkpoint or are damaged or truncated, make `loadCheckpoint()` raise an exception
([troubleshooting](troubleshooting.md)). Mixed and double precision, which both store the fluid in double, are not
told apart: load a checkpoint of the force only with the precision that wrote it. A checkpoint of version 0.1.0 has no
drag scheme in its header,
and loads only in a Context with the explicit drag; checkpoints of versions 0.1 and 0.2 load only in a Context
without fluid fluctuations, with the `BounceBack` wall scheme and with periodic faces; checkpoints of versions 0.1
to 0.4 load only in a Context with the nearest node. The velocities and densities
of the faces are not checked: those of the new Context are used. The checkpoints work with every combination of
fluid fluctuations, wall scheme and open faces, on every platform: the restarted run is identical, bit for bit,
to the uninterrupted one, and the time filter of the `Density` faces needs nothing more, since it reads the
velocity of the previous step from the populations.

### `saveCheckpointFile(context, file)`, `loadCheckpointFile(context, file)`

Write a checkpoint of the whole run to a file, and load it, with any
[domain decomposition](#setdomaindecompositionpx-py-pz-getdomaindecomposition): a run of 4 ranks can continue with 8,
with another division of the lattice, or with one domain, and a run of one domain with several. Every rank must call
them. The file holds:

- the populations of the whole lattice, in the order of the node index $`i + n_x(j + n_y k)`$ whatever the
  decomposition, written and read by every rank for the nodes of its domain at their place in the file (MPI-IO, a
  collective write and read, with no gathering on one rank);
- the particles (time, step count, box, positions, velocities, global parameters), the same on every rank;
- for every rank, its OpenMM checkpoint and the part of the state of the force that belongs to it: the random numbers
  already drawn for the next step, the force on the walls of the last step and, on the Reference platform, the state
  of the random number generator of the force.

Loaded with the **same decomposition**, each rank takes its own OpenMM checkpoint and its own part, and the run
continues exactly, bit for bit, also with the fluctuating fluid. With **another decomposition**, or another number of
ranks, the fluid is restored exactly and the particles from their State (positions, velocities, box, time, step count),
exactly in double precision; in single precision OpenMM keeps the positions in float, wrapped into the box, so the
position of a particle that has left the box is set again rounded to float, and in mixed precision it keeps a float and
a float correction, so such a position changes only in its last bits. The random number generators cannot be
restored: they belong to the Context of each rank (OpenMM's generator on the GPU platforms), and a rank of the new
decomposition has no counterpart in the old one. Each rank then keeps the generator of its new Context, seeded with the
seed of the force and its rank ([`setRandomNumberSeed()`](#setrandomnumberseedseed-getrandomnumberseed)): a run with
fluctuations or at a temperature continues with new random numbers, statistically equivalent, and a run without random
numbers (no fluctuations, temperature zero) continues as the uninterrupted one: exactly in double precision, to rounding
in mixed and single precision, where OpenMM rebuilds its representation of the positions, whose last bits may
differ. Choose a new seed, or 0 (a new one at every run), so that the new numbers do not repeat those of the start of
the run. The force on the walls ([`getWallForce()`](#getwallforcecontext)) is zero until the next step in that case.

The file is written to `file + '.tmp'` and then renamed, so an interrupted write never damages an existing checkpoint.
With one domain it needs no MPI, and it is the way to continue a run of one domain with several. `loadCheckpointFile()`
also reads the files that `openmmlbm.saveCheckpoint()` writes with one domain, but only in a Context with one domain. In
double precision the populations take 152 bytes per node (0.32 GB for $`128^3`$ nodes, 20 GB for $`512^3`$), whatever
the precision of the platform, which keeps them exact. Like OpenMM checkpoints, the file is specific to the platform,
the precision and the System.

```python
force.saveCheckpointFile(context, 'run.chk')
# ... later, in a new Context of the same System, with any decomposition:
force.loadCheckpointFile(context, 'run.chk')
```

### `openmmlbm.saveCheckpoint(file, context, force)`, `openmmlbm.loadCheckpoint(file, context, force)`

Functions of the module `openmmlbm` that write and read one file with the whole state. With one domain the file holds
both checkpoints: OpenMM's (`context.createCheckpoint()`) and the force's (`force.createCheckpoint(context)`), as in
version 0.3. With more than one domain `saveCheckpoint()` writes the file of
[`saveCheckpointFile()`](#savecheckpointfilecontext-file-loadcheckpointfilecontext-file), and every rank must call it.
`saveCheckpoint()` writes to `file + '.tmp'` and then renames it, so an interrupted write never damages an existing
checkpoint. `loadCheckpoint()` reads both kinds of file and restores positions, velocities, box, time, step count,
the fluid and, with the same decomposition, the random numbers; it raises `ValueError` if the file is not a
checkpoint, or is a truncated file of one
domain. A file of one domain loads only in a Context with one domain: to continue a run of one domain with several,
write its checkpoint with `force.saveCheckpointFile()`.

### `openmmlbm.LBMCheckpointReporter(file, reportInterval, force)`

A reporter for `openmm.app.Simulation`: every `reportInterval` steps it calls
`saveCheckpoint(file, simulation.context, force)`, replacing the previous checkpoint. It is the counterpart of
OpenMM's `CheckpointReporter` for a System with an `LBMForce`. With more than one domain every rank must have it.

### `writeFluidFile(context, file, head, tail, arrays, doublePrecision)`

The writer of the files of the fluid of [`LBMVTKReporter`](#openmmlbmlbmvtkreporterprefix-reportinterval-force),
which can serve other formats with raw binary arrays: it writes the text `head`, then each array named in `arrays`
(separated by spaces: `density` in Da/nm³, `velocity` in nm/ps with its three components together, `solid`, one byte
per node) after its size in bytes as an 8-byte integer, with the values of all the nodes in the order of the node
index, in single precision unless `doublePrecision`, then the text `tail`. Every rank must call it: with more than one
domain each rank writes the nodes of its domain (MPI-IO) and rank 0 the head, the sizes and the tail.

## Changing parameters in a Context

### `updateParametersInContext(context)`

Copies the current values of the force into an existing Context. Change the values with the setters,
then call this method:

```python
force.setBodyAcceleration(mm.Vec3(0, 0, 0))
force.updateParametersInContext(context)
```

It updates:

- the body acceleration;
- the friction, the temperature (also of a fluctuating fluid) and the coupling scheme;
- the frequency of the removal of the fluid momentum;
- the frequency and the limit of the Mach number check;
- the velocities and the densities of the open faces;
- the check of the copies of the particles (`setParticleCopiesCheck()`).

The grid size, the fluid density and viscosity, the solid nodes, the wall scheme, the types of the faces, the set of
coupled particles, the drag scheme, the interpolation stencil, the fluid fluctuations, the domain decomposition and
the exchange of the halo cannot be changed this way: the method raises an error if they differ from those of the Context. The
initial velocity and the random seed are used only when the Context is created. To change any of
these, create a new Context, and transfer the fluid with `getFluidState()` and `setFluidState()` if
the grid is the same. `Context.reinitialize()` also restarts the fluid from its initial state.

## Other methods

### `usesPeriodicBoundaryConditions()`

Always `True`: the fluid fills the periodic box.

### `LBMForce.isinstance(force)`, `LBMForce.cast(force)`

Static methods to recognize an `LBMForce` among the forces of a System and to obtain it with its own
methods, for example after deserialization:

```python
lbm = [LBMForce.cast(f) for f in system.getForces() if LBMForce.isinstance(f)][0]
```

### Methods inherited from `Force`

`setForceGroup()`, `getForceGroup()`, `setName()` and `getName()` work as for every OpenMM force. The
fluid advances during the force evaluation of each integration step, so the force must be in a group
that the integrator evaluates; by default the integrator evaluates all groups.

## Serialization

`openmm.XmlSerializer` saves and loads an `LBMForce`, alone or as part of a System, with all its
parameters: grid, fluid properties, friction, temperature, random number seed, body acceleration, initial
velocity, frequencies, Mach limit, coupling and drag schemes, interpolation stencil, fluid fluctuations, wall
scheme, solid nodes, the
type, velocity and density of each face, coupled particles, domain decomposition, check of the copies of the
particles, exchange of the halo of the density and of the velocity, force group and name. The fluid
of a Context is not part of it. The XML has version 9. Older XML still loads: versions 1 to 3 (written by version
0.1.0) with the explicit drag, versions 1 to 4 (versions 0.1 and 0.2 of the plugin) without fluid fluctuations,
versions 1 to 5 with the `BounceBack` wall scheme, versions 1 to 6 with periodic faces, versions 1 to 7 (version
0.3 of the plugin) with one domain and the check of the copies on, and versions 1 to 8 (version 0.4) with the
nearest node. Older versions of the plugin cannot
read newer XML. Import `openmmlbm` before
deserializing. A force deserialized on its own is returned as a generic `openmm.Force`; obtain the
`LBMForce` with `LBMForce.cast()` (see the [serialization example](examples.md#serialization)).

## Errors

Invalid settings raise a Python `Exception` with the messages listed in
[troubleshooting](troubleshooting.md#error-messages), most of them when the Context is created (for example open
faces with the removal of the fluid momentum, or a single open face on an axis). Some conditions only print a
warning on stderr: a relaxation time outside [0.505, 2]; with coupled particles and the explicit drag,
$`\tau > 1.7`$ (not with the three-point stencil), $`\gamma\Delta t > 1`$,
$`\gamma\Delta t \ge 2/(1 + K_{\max} m/m_c)`$ (the explicit drag may become unstable), and fluid fluctuations with the
`EulerMaruyama` scheme at a temperature and friction above zero (the particles are then too hot); fluctuations of the
fluid larger than those validated, $`k_BT`$ above 1/3000 in lattice units
([`setFluidFluctuations()`](#setfluidfluctuationsfluctuations-getfluidfluctuations)); and, with fluid fluctuations,
regularized walls or `DensityVelocity` faces with $`\tau`$ outside $`[0.586, 3.41]`$, where the fluid next to them is
too hot, by 14% at $`\tau = 0.55`$ and 70% at $`\tau = 0.52`$ on the first plane
([theory.md](../theory.md#7-fluctuating-fluid-implemented-on-all-platforms), section 7). With the domain decomposition
only rank 0 prints them.
