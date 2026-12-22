# Changelog

All notable changes to openmm-lbm are recorded here. Versions follow semantic versioning; in the 0.x
versions the API may still change.

## 0.6.11 (2026-12-22)

A warning when the explicit drag reaches the stability limit of the heaviest coupled particle alone with its cell,
below $`\gamma\Delta t = 1`$, the linear stability of the explicit drag in the documentation with a script that
reproduces its thresholds, and a revision of the documentation: the momentum balance with the walls, the origin of
the regularized walls and open faces in the thread-safe boundary condition, and the non-equilibrium stress computed
before the forces. Apart from the warnings printed when a Context is created, the C++ code of the plugin computes
what version 0.6.10 computed, and its comments and documentation strings are corrected where the documentation
was.

### Added
- A warning when, with the explicit drag, $`\gamma\Delta t`$ reaches or exceeds $`2/(1 + K m/m_c)`$, the stability
  limit of the heaviest coupled particle alone with its cell ($`m`$ its mass, $`m_c`$ the mass of fluid in a cell,
  $`K`$ the largest self weight of the interpolation stencil: 1, or 1/8 for the three-point stencil). Heavy particles,
  or several particles at a node, can be unstable below $`\gamma\Delta t = 1`$, where no warning was printed; the
  warning says that the explicit drag may become unstable in a range that has not been validated and recommends the
  centred drag. Particles that share nodes can be unstable below the limit.
- `devtools/explicit_drag_stability.py`: the thresholds of $`\gamma\Delta t`$ of the explicit drag from the spectral
  radius of the linearized operator of one step, compared with the limit of a closed cell (hypotheses in the script).

### Changed
- The warning for $`\gamma\Delta t > 1`$ also recommends the centred drag, and states that the relative velocity grows
  without bound for $`\gamma\Delta t > 2`$ in a fluid that does not respond, instead of $`\gamma\Delta t \ge 2`$: at
  $`\gamma\Delta t = 2`$ the deterministic motion keeps its amplitude.

### Tests
- `testDragStabilityWarning`: the new warning is printed at and above the limit for the nearest node, the trilinear,
  Keys and three-point stencils, and not below it, not for uncoupled particles and not with the centred drag;
  `testFrictionWarning` checks that the warning for $`\gamma\Delta t > 1`$ recommends the centred drag.

### Documentation
- `docs/theory.md` section 2, Stability of the explicit drag: linearized around a fluid at rest, with the particles at
  fixed positions, periodic boundaries and bounce-back walls, the step is stable for
  $`\gamma\Delta t\,(1 + \lambda_{\max}(B)) < 2`$, with $`B_{kl} = \sqrt{m_k m_l}/m_c\sum_j\xi_{kj}\xi_{lj}`$ over all
  the coupled particles. The limit of the heaviest particle alone, used by the warning, guarantees stability only
  when the stencils do not overlap. The thresholds of the linear model are listed apart from the four measured on the
  Reference platform, which they reproduce, and never fall below the limit of a closed cell, which is reached in a
  channel one node wide. The limit of a closed cell is no longer described as "conservative in the cases measured".
  Section 6, `docs/user_guide/api_reference.md` and `docs/user_guide/troubleshooting.md` list the new warning, and
  `docs/architecture.md` the new script.
- The momentum balance with the walls, which are fixed, replaces the statements that the total momentum of particles,
  fluid and walls is conserved: `getWallForce()` is the momentum transferred to the walls during the last lattice
  step divided by its duration, and with the removal of the fluid momentum switched off the momentum of particles and
  fluid changes in each step by the impulse exchanged with the outside minus the momentum transferred to the walls and
  the momentum that leaves through open faces (`docs/theory.md`, sections 1, 2 and 9,
  `docs/user_guide/api_reference.md`, `docs/user_guide/examples.md`, `docs/validation.md`, the documentation of
  `getWallForce()` in `LBMForce.h`); by default the momentum of the fluid is removed at every step. The balance is
  written for the lattice momentum $`\mathbf j`$ of the fluid; the hydrodynamic momentum of `getFluidFields()`
  differs from it by $`M\mathbf g\,\Delta t/2`$, which drops out of the change over a step when the mass and the
  acceleration are constant, not necessarily with open faces.
- `docs/theory.md` section 7, Walls: the bounce-back returns the fluctuations it receives and adds no independent
  noise, which is no longer described as a thermal accommodation coefficient equal to zero, a quantity that the
  isothermal model does not define (also in `docs/user_guide/api_reference.md`, wall schemes).
- The thermal equilibrium of the fluid next to the walls is exact within the linearized model (`docs/theory.md`,
  section 1, `docs/user_guide/api_reference.md`, wall schemes, the documentation of `BounceBack` in `LBMForce.h`).
- `docs/theory.md` section 1, Regularized walls: the reconstruction shared by the regularized walls and the open faces
  extends the thread-safe boundary condition of Montessori et al. (2024) and Lauricella et al. (2025), given in its
  general Hermite form by eq. A5 of the appendix of the latter. The section separates what comes from it (the
  equilibrium at the imposed values, the extrapolated non-equilibrium part in its Hermite projection, the
  reconstruction of the unknown populations alone) from what the plugin adds (the Guo term, the random part,
  $`\rho_b`$ from the mass balance, the treatment of the `Velocity` and `Density` faces), states that the Hermite sum
  of eq. A5 is truncated at the second order, and that the halfway bounce-back does not belong to this family. The
  statement that the regularized walls solve a Couette flow exactly for every $`\tau`$ is removed.
- The reflection of a coupled particle at a wall reverses every component of its velocity, no longer described "as
  for a no-slip wall" (`docs/theory.md` section 2, `docs/user_guide/api_reference.md`).
- `docs/theory.md` section 1, How the plugin computes the non-equilibrium stress: the stress computed with the
  equilibrium at the unshifted velocity no longer "holds the half forcing"; the terms linear in the force cancel
  between the shifted equilibrium and half the source term, and the two stresses differ by
  $`\mathbf F\mathbf F/(4\rho)`$, a difference that leaves the zeroth and first moments of the collision unchanged.
  The definition of the non-equilibrium stress is described as including the second Hermite moment of half the source
  term.
- `docs/theory.md` section 1: the second kernel of the fluid update also reads the force density of the node and,
  with a fluctuating fluid, its random numbers; the removal of the fluid momentum and the coupling of the particles
  run between the two kernels; the plugin computes the non-equilibrium stress with the whole second-order Hermite
  polynomial.
- `docs/user_guide/interpolation.md` section 4: with the centred drag the velocity of a node is
  $`(\mathbf j + \mathbf G/2)/\rho`$.
- `docs/theory.md` section 1, exact Poiseuille flow with bounce-back: the uniform velocity offset
  $`g\,(8\tau - 7)/(8\,(\tau - 1/2))`$ follows from the regularized collision, which relaxes the stress with
  $`\omega`$ and the ghost moments with frequency 1 as the collision operator of Ladd, and vanishes at
  $`\tau = 7/8`$ as found by Ladd and Verberg (new reference 32); the explanation as a two-relaxation-time scheme with
  odd moments at frequency 1 is removed. Same comment in `tests/TestLBMFluid.h`.
- A review of the documentation against the code, with the statements that did not hold corrected:
  - `Density` faces: their density holds closer to the face node than the imposed values of the other faces (a
    hydrostatic balance over 15.6 instead of 17 nodes in a box of 16), and their time filter changes the steady flow
    where the face node does not have the density of the face; the staggered momentum is conserved only without
    forces and with an even number of nodes;
  - explicit drag: the fluid before the step is half a step back only with respect to the force on its node; the
    real stability bound decreases with the mass of the particles at a node and lies between that of a closed cell
    and 2 (measured: about 1.4 for one bead of 100 Da, 0.3 for one of 1000 Da), where no warning is printed below
    $`\gamma\Delta t = 1`$; the kinetic temperature without fluid fluctuations follows the instantaneous response of
    the fluid, not the steady self-mobility;
  - with a fluctuating fluid outside $`0.586 \le \tau \le 3.41`$ the fluid next to regularized walls and
    `DensityVelocity` faces is too hot (14% at $`\tau = 0.55`$, 70% at 0.52), not slightly away from equilibrium; the
    interval is a limit of the construction of the random part; the Mach number check also sees the thermal
    velocities of the nodes; the `NVE` scheme keeps the fluctuations of the fluid;
  - checkpoints: format version 6 with the interpolation stencil, and mixed and double precision not told apart;
    positions in mixed precision change only in their last bits; $`\tau`$ is printed only in warnings; with an
    interpolation stencil a particle between an open face and the first node is coupled to the opposite face; the
    32-bit limit counts one layer of halo nodes, two with Keys on the GPU platforms, and on the Reference platform it
    applies to the whole lattice;
  - smaller corrections in `docs/theory.md`, `docs/architecture.md`, `api_reference.md`, `glossary.md`,
    `interpolation.md`, `lattice.md`, `troubleshooting.md` and the README, and the authors of references 3 and 4.
- `docs/theory.md` section 1, regularized walls: what they take from the non-equilibrium extrapolation of Guo, Zheng
  and Shi (reference 26), whose node on the boundary already sends post-collision populations, and how they differ
  from it (rebuilt by the fluid node after the streaming, stress by Hermite projection, density from the mass
  balance instead of that of the fluid node).

## 0.6.10 (2026-12-14)

The OPEP8 example in a Couette or a Poiseuille flow between walls, the walls and flows of the examples in a module of
their own, every option and reusable function of the examples in the documentation, and a restart with VTK files
corrected. The library of the plugin, its C++ code and its Python wrapper, is that of version 0.6.8: the results of
the plugin are the same. Without the new options the scripts give the runs of 0.6.9, file by file, apart from the
collection of VTK files at a restart of `cocomo/diffusion.py` and `opep/main.py`.

### Examples
- `fluid/flow.py`: the walls and the imposed flows that `cocomo/shear.py` and `cocomo/poiseuille.py` had in their own
  code, as reusable functions: the Couette faces and profile (`set_couette_faces()`, `couette_profile()`,
  `couette_shear_rate()`, `rest_plane()`, `couette_faces()`), the Poiseuille channel and profile
  (`set_poiseuille_channel()`, `channel_walls()`, `poiseuille_acceleration()`, `poiseuille_profile()`), the starting
  fluid (`set_fluid_profile()`), the wall potential (`wall_potential()`, `check_wall_arguments()`), the Mach check
  (`sound_speed()`, `check_mach()`) and the reporters `ProfileReporter` and `FlowTemperatureReporter`. The two
  scripts use it and give the same results, bit for bit, on Reference (every output file of six runs and two
  restarts, apart from the date in the header of the trajectory). New test `test_flow_profiles`;
  `test_wall_potential` takes the potential from `flow.py`.
- `opep/main.py --flow couette|poiseuille`: the OPEP8 model in the Couette flow of `cocomo/shear.py` or in the
  Poiseuille channel of `cocomo/poiseuille.py`, with the functions of `flow.py`; the third side of `--box` is the
  height. `--velocity` (default 0.5 nm/ps, refused above Mach 0.1), `--position` (start of the structure from the
  plane at rest or from the centre line; a structure within one lattice spacing of a face or wall stops the script),
  `--wall-potential none|wca|hertz` with `--wall-epsilon` and `--wall-sigma` (force group 5, outside the energies
  printed around the minimization) and `--profile`. The fluid starts with the steady profile and the particles with
  the flow at their height; `<prefix>_temperature.txt` has the temperature relative to the flow and
  `<prefix>_profile.txt` the profile of the fluid; the prefix ends with `_couette` or `_poiseuille`. `--flow` needs
  the fluid, and the options of the flow need `--flow`. Without `--flow` the script gives the same results as
  before, bit for bit (every output file of six runs and a restart on Reference). New tests
  `test_opep_main_flow_profile` (the profiles of the two flows at zero temperature against the exact ones, the planes
  of the wall potential, the start of the structure), `test_opep_main_flow_refuses` and `test_opep_main_flow_restart`,
  and two runs in `test_example_runs`.

### Fixed
- A restart of `cocomo/diffusion.py` and `opep/main.py` with `--vtk` cuts the collection `<prefix>.pvd` at the
  checkpoint, as `shear.py` and `poiseuille.py` do: before, the VTK files written after the checkpoint by the
  interrupted run were listed twice (21 data sets instead of 18 in a run of 60 steps with a checkpoint at 20 and a
  stop at 30). New test `test_vtk_restart`.

### Documentation
- `examples/README.md` describes every option of the examples. The options common to the simulation scripts now
  include the time step (`--dt`), the lattice spacing (`--spacing`), the friction (`--friction`) and the steps between
  reports (`--report`, `--interval`), with their defaults. With each example come its own options: `--velocity` and
  `--mass` of `particle/kick.py`, `--cells` and `--velocity` of `particle/thermal.py`, `--flow` and `--cells` of
  `particle/uniform_flow.py`, `--amplitude` of `fluid/initial_state.py`, `--no-fluid-fluctuations` of
  `cocomo/shear.py` and `cocomo/poiseuille.py`, `--max-lag` and `--fit` of `cocomo/msd.py`, `--probe`, `--points` and
  `--list` of `cocomo/surface.py`, and a new section on `plot.py`.
- The reusable functions of the examples:
  - the functions of the box in `cocomo2.py` and `opep8.py`: `box_sides()`, `lattice_nodes()`, `box_vectors()`,
    `box_text()`, `grid_text()` and `periodic_image_warnings()`;
  - the other functions of the scripts: `read_residues()`, `check_one_per_residue()`, `warn_mapping()`,
    `restraint_summary()` and `reference_summary()`, and `energies()` and `amino_acid()` of `opep8.py`;
  - in `docs/user_guide/finite_size.md`, the functions of `finite_size.py`: `coefficients()`,
    `reduced_coefficients()`, `dynamic_viscosity()` and `correction()`.
- `CONTRIBUTING.md`: before every release, before the version commit and the tag, the documentation is checked
  against the API and the options of the examples.
- The walls and flows of the examples: the section `fluid/flow.py` of `examples/README.md`, and in its section on
  `opep/main.py` the walls and flows, the files and the restart; the README and the tutorial name the flows of
  `opep/main.py`.

## 0.6.9 (2026-12-10)

Rectangular boxes in the examples of the coarse-grained models of proteins, the finite-size correction of the
diffusion coefficients in a periodic box, cubic or rectangular, tests of the coupling in a rectangular box and of the
domain decomposition on a lattice with three different sides, a stricter check of the decomposition runs, and where
the ranks of a run on several GPUs write their files. The library of the plugin, its C++ code and its Python wrapper,
is that of version 0.6.8: the results of the plugin are the same, and the new C++ code is in the tests. With a cubic
box the scripts give the runs of 0.6.8, file by file.

### Examples
- Rectangular boxes in `cocomo/diffusion.py`, `cocomo/kick.py` and `opep/main.py`: `--box L` for a cubic box, as
  before, or `--box LX LY LZ` (nm) for a box with three different sides; `kick.py` also takes `--nodes NX NY NZ`.
  With the fluid each side must be a whole number of lattice spacings, checked side by side and never changed: the
  script stops and gives the nearest valid sides; without fluid (`--no-lb`) the sides need only be finite and
  positive, so a box that is not a whole number of spacings, refused before with `--no-lb` too, now runs. The lattice,
  the box vectors of the System and of the Topology, the centring of the structure, the CRYST1 record of
  `--write-beads` and the printed summary follow the three sides; a restart with another box stops. `--box L` and
  `--box L L L` give the same run, and with a cubic box the scripts give the runs of 0.6.8, file by file, with the
  same printed summary. The shared functions are in `cocomo2.py` and, copied, in `opep8.py` (`box_sides()`,
  `lattice_nodes()`, `box_vectors()`, `periodic_image_warnings()`). Tests in `python/tests/TestExamples.py`.
- A warning, which does not stop the run, when a chain of the starting structure may interact with its own periodic
  image: its extent along an axis, or its size, plus the cutoff of the model exceeds a side of the box
  (`examples/README.md`, Rectangular boxes).
- The finite-size correction of the diffusion coefficients in a periodic box, cubic or rectangular, along each axis:
  `examples/cocomo/finite_size.py` computes the coefficients $`C_\alpha = -6\pi\eta\,\Delta G_{\alpha\alpha}`$ of
  the box, with $`\Delta G = \lim_{r\to 0}[G_\mathrm{PBC} - G_\infty]`$ the periodic Oseen tensor with zero mean
  flow minus that of the infinite fluid, by Ewald summation with an analytic self term, and
  $`D_{\alpha,\infty} = D_{\alpha,\mathrm{PBC}} + k_BT C_\alpha/(6\pi\eta)`$; in a cube
  $`C = 2.837297/L`$ (Hasimoto; Yeh and Hummer). `msd.py --finite-size` prints the coefficients, the correction of
  each component and the corrected values after the measured ones, which it does not replace; the viscosity is given
  as `--dynamic-viscosity` (mPa s) or as `--viscosity` and `--density`. Without the option `msd.py` prints what it
  printed before. Tests: the cubic constant, independence of the Ewald parameter and of the cutoffs, permutations
  and scaling, the boxes of Busch and Paschek (2023, 2024; components that vanish and that are negative) within
  $`10^{-9}`$ in $`\zeta_\alpha = C_\alpha L_\alpha`$, a second Ewald splitting and the isotropic sum of Yeh and
  Hummer for the mean; the accuracy is verified on those boxes, not for much more elongated ones. A temperature,
  viscosity, density, Ewald parameter or edge of the sums that is not finite and positive is an error (the kinematic
  viscosity and the density each before their product), and `msd.py` reports it before reading the trajectory. New
  page of the user guide: [finite_size.md](docs/user_guide/finite_size.md).

### Tests
- The coupling in a rectangular box, on every platform: `testRectangularBoxPermutation` (a box with three different
  sides and the same box with its axes permuted cyclically, particles near the faces, four stencils, both drags),
  `testRectangularBoxReplica` (a cube and its periodic replica along each axis) and `testRectangularBoxEquilibrium`
  (equipartition of a fluctuating fluid and of coupled particles along each axis of a 6 x 8 x 10 box); see
  docs/validation.md. The C++ code of the plugin is unchanged.
- `python/tests/mpi_decomposition.py --grid NX NY NZ`: the domain decomposition on a lattice with three different
  sides, for example 8 x 10 x 12 nodes, with the solid nodes placed as on the default lattice and the coupled particles
  placed from the borders of the blocks, so that their stencils reach across the borders of every divided axis and
  across the periodic boundaries; for each particle case the script prints which borders the coupling reaches, and a
  divided axis that no stencil reaches is a failure. The default lattice, 8 x 6 x 6, runs as before. The CI runs both
  lattices on the CPU with 2, 4 and 8 ranks.
- `python/tests/mpi_decomposition.py`: a run continued from a checkpoint with another decomposition, or with one domain,
  is compared bit for bit with a run restored in the same way (a new Context set from the State and the fluid of the
  checkpoint) instead of the uninterrupted run, whose difference is printed; right after the restore the positions,
  also wrapped into the box, the velocities, the fluid, the time and the step count are compared too. The GPU
  platforms of OpenMM wrap the positions into the box when they are set in a new Context, so in double precision a
  particle outside the box at the checkpoint may continue with a difference in the last bit of its position (seen on
  CUDA and OpenCL with 2 x 2 x 2 domains of the 8 x 10 x 12 lattice; OpenMM alone does the same). A run continued with
  the same decomposition is still compared with the uninterrupted one.
- `devtools/check_mpi_decomposition.py`: a run of `python/tests/mpi_decomposition.py` passes only if `mpirun` exited
  with code 0, no line has FAILED and every rank printed every line that the script prints with those arguments; a run
  that stops early, loses a rank or hangs until a timeout prints no FAILED. The CI runs each decomposition under a
  timeout and checks its log with it, instead of looking for FAILED only.

### Documentation
- Running on several GPUs: the checkpoints and the VTK files of the fluid are written by all the ranks with MPI-IO;
  on one node the local disk will do, on several nodes they need a file system shared by the nodes on which the POSIX
  locks of MPI-IO work. With an NFS server that refuses concurrent locks the ranks may wait in `fcntl()` forever; turning
  off the locks of Open MPI's MPI-IO is safe on one node only. A troubleshooting entry for a run that hangs there.
- docs/validation.md: the decomposition on GPUs with both lattices on one node with four GPUs and on two nodes with
  four GPUs each, and the GPU tests without MPI with OpenMM 8.3.1 and 8.6.1.

## 0.6.8 (2026-12-03)

The examples of the coarse-grained models of proteins, COCOMO2 and OPEP8: the OPEP8 model apart from its run, the
interpolation stencil and the density of the fluid, harmonic restraints, all-atom and one-bead-per-residue
structures, a reference structure for the folded domains, and a check of the inputs at a restart. The C++ code of the
plugin is that of version 0.6.0, apart from comments: the results of the plugin are the same. With their defaults the
COCOMO2 scripts give the runs of 0.6.7, file by file, and write one more file, `<prefix>_inputs.json`; the fluid of
`opep/main.py` has the density of water at 310 K, 993.3 kg/m³.

### Examples
- The COCOMO2 and OPEP8 scripts (`cocomo/diffusion.py`, `cocomo/kick.py`, `cocomo/shear.py`,
  `cocomo/poiseuille.py`, `opep/opep8.py`) take `--stencil`, the interpolation stencil of the coupling (default
  `NearestNode`), and `--density`, the density of the fluid in kg/m³ (default 1000, 993 in `cocomo/kick.py`, as
  before). At the start they print the lattice spacing, time step, relaxation time, density and stencil that the
  plugin uses. With the defaults the runs are those of 0.6.7, file by file. Test in `python/tests/TestExamples.py`.
- `examples/opep/opep8.py` holds only the OPEP8 model and stands alone: the functions that it took from
  `cocomo2.py`, `read_beads()`, `chain_ranges()`, `read_domains()` and `centred()`, are copied into it, with a test
  that they give the same results. The run is in the new driver `examples/opep/main.py`, with the options and
  defaults of `opep8.py`: the same command gives the same run, file by file. Run as a script, `opep8.py` points to
  `main.py`.
- `examples/opep/main.py` works as `cocomo/diffusion.py`: parameter sets (`--preset ubiquitin` and `smoke`, from the
  all-atom structure of ubiquitin, `opep/data/1ubq.pdb`, PDB entry 1UBQ), output files with a prefix (trajectory,
  log, temperature, centre of mass of the protein and of every chain, final state), checkpoints and `--restart`,
  `--vtk`, and `--no-lb` for Langevin dynamics without fluid. Without `--preset` the defaults are those of before and
  the same command gives the same trajectory. The line on the structure gives the residues outside the folded
  domains and, among them, those with a disordered type (GLY, ALA and PRO keep theirs): for ubiquitin, the four of
  the flexible tail 73-76, two with a disordered type. Tests of the presets and of the restart, with and without the
  fluid.
- The default density of the fluid in `examples/opep/main.py` is 993.3 kg/m³, that of water at 310 K and 1 atm, the
  temperature and viscosity of its defaults (it was 1000 kg/m³). This changes the runs with the defaults; with
  `--density 1000` they are those of before. The COCOMO2 scripts keep their defaults.
- Harmonic restraints in the COCOMO2 and OPEP8 scripts (`cocomo/diffusion.py`, `cocomo/kick.py`, `cocomo/shear.py`,
  `cocomo/poiseuille.py`, `opep/main.py`): `--restrain I [I ...]` and `--restrain-file FILE` hold particles,
  numbered from 1 in the whole structure, near their starting positions, with the constant `--restrain-k` (default
  1000 kJ/mol/nm²) on the distance in the periodic box. The anchors are the starting positions of the structure
  centred in the box, and a restart takes them again from the structure. New functions `restrained_particles()`,
  `restraint_force()` and `restraint_summary()` in `cocomo2.py` and `opep8.py` (the same code, copied), and the
  arguments `restrained`, `positions` and `restraint_k` of their `create_system()`. Without these options the runs
  are those of before, file by file. Tests of the functions (energy and force across a face of the box, errors), of
  the options in the five scripts, and of the restart with restraints.
- All-atom and one-bead-per-residue structures in both models. The COCOMO2 scripts take `--all-atom FILE` instead
  of `--pdb`, with a bead at the alpha carbon of every residue (new `cocomo2.alpha_carbon_beads()`), and
  `cocomo/diffusion.py` takes `--write-beads`. `read_beads()` of both models stops at a file with more than one
  record for a residue (an all-atom file given to `--pdb`, with a pointer to `--all-atom`) and at a residue number
  that comes back after other residues of its chain (two chains with the same identifier one after the other);
  `alpha_carbon_beads()` and `opep8.side_chain_beads()` stop at a residue that comes back. `write_beads()`, now in
  both models, writes a REMARK with the model and its mapping, and refuses chains that would not be read back;
  `read_beads()` warns when it reads the file of the other model, whose particles sit elsewhere in the residues,
  and uses the positions as they are. The `--write-beads` file of `opep/main.py` gains that REMARK line. Tests of
  the readers and writers of both models and of the options.
- A reference structure for the folded domains in the COCOMO2 and OPEP8 scripts (`cocomo/diffusion.py`,
  `cocomo/kick.py`, `cocomo/shear.py`, `cocomo/poiseuille.py`, `opep/main.py`): `--reference FILE`, an all-atom
  structure, for example the crystal structure of the protein, independent of the starting positions (`--pdb` or
  `--all-atom`). It is reduced to one particle per residue by the mapping of the model of the run, and the elastic
  network takes its distances from it; in COCOMO2 the surface of every residue is computed from its heavy atoms as
  `surface.py` computes it, each chain alone, instead of `--surface`. The scripts stop unless the reference holds the
  residues of the structure one by one (the same chains, identifiers, lengths and amino acids), every residue with
  all its heavy atoms, and unless every folded domain lies inside one chain; they print the RMSD of every domain
  between the starting structure and the reference. New functions `read_residues()`, `map_residues()`,
  `read_reference()`, `check_reference()`, `check_domains()`, `domain_rmsd()` and `reference_summary()` in
  `cocomo2.py` and `opep8.py` (those that do not depend on the model are the same code, copied), and
  `cocomo2.residue_surfaces()`; `alpha_carbon_beads()` and `opep8.side_chain_beads()` read the file with
  `read_residues()`, with the same results. Without `--reference` the runs are those of before, file by file. Tests
  of the functions of both models, of the System that the five scripts build, and of the restart with a reference.
- Checks of the structures and of the restart in the same scripts, after a review:
  - `--all-atom`, and `--reference`, stop at a file with one record per residue, which is not all-atom (it is read
    with `--pdb`); before, COCOMO2 took it as alpha carbons without a word.
  - OPEP8 leaves the C-terminal oxygens of CHARMM (OT1, OT2) and GROMACS (OC1, OC2) out of the side chain, as OXT.
  - Every folded domain, a range or a line of a file, must lie inside one chain of the structure, also without
    `--reference` (`check_domains()`); before, a range beyond the structure or across two chains was taken as given.
  - `check_reference()` checks the heavy atoms of every residue by their names in the PDB (`HEAVY_ATOMS`), with the
    names of CHARMM and GROMACS for the C-terminal oxygens and CD for CD1 of ILE, and refuses other atoms, so that a
    terminal oxygen cannot take the place of a missing atom.
  - `--surface` and `--reference` can be given together: the elastic network comes from the reference and the
    surfaces from `--surface`, for example those of a complex; without `--surface` they come from the reference.
  - `diffusion.py`, `shear.py`, `poiseuille.py` and `opep/main.py` write `<prefix>_inputs.json`, the SHA-256 of the
    input files, of the System and of the integrator, at the start of a run; a restart stops when they differ, so
    that a structure, reference, surface, domain, restraint or time step, or with `--no-lb` the temperature or the
    friction of the Langevin dynamics, cannot change silently between two jobs of a run (`check_inputs()`). The
    comparison is exact: a restart on another machine may stop, since the distances of the elastic network and the
    surfaces that the scripts compute may differ there in their last digits.
  The runs with valid inputs are those of before, file by file, apart from the new file `<prefix>_inputs.json`.

## 0.6.7 (2026-12-01)

An example with another coarse-grained model of proteins, OPEP8, with folded domains and disordered regions
(`examples/opep/opep8.py`), and a section of the user guide on particles held in place by a harmonic restraint.
The C++ code of the plugin is that of version 0.6.0, apart from comments: the results of the plugin are the same.

### Examples
- `examples/opep/opep8.py`: the OPEP8 coarse-grained model of proteins, one particle per residue, with folded
  domains held by an elastic network and disordered regions with their own types of residue; its parameters are in
  the file. It converts an all-atom PDB file, takes the folded domains in the format of the COCOMO2 scripts and runs
  the protein in the fluid. Tests of the three nonbonded forms, with the shift, the switching function and the
  forces, and of the topology, in `python/tests/TestExamples.py`.

### Documentation
- `api_reference.md`, particles held in place: a coupled particle is held in place by a harmonic restraint of OpenMM
  on its position, added before the `LBMForce`. It still exchanges the drag with the fluid and holds it like a fixed
  point. A zero mass keeps a particle fixed only if it is not coupled, and the fluid then flows through it. The
  troubleshooting entry on massless particles points there.
- `examples/README.md`, the tutorial and the README describe the OPEP8 example.

## 0.6.6 (2026-11-11)

Two examples of a protein in a flow out of equilibrium, a double Couette flow between moving open faces
(`examples/cocomo/shear.py`) and a Poiseuille flow between walls (`examples/cocomo/poiseuille.py`), with a repulsive
wall potential for the beads; several proteins in the COCOMO2 examples, each with its own elastic network; a test of
the fluctuating fluid between moving open faces; the documentation describes and validates the plugin on its own.
The C++ code of the plugin is that of version 0.6.0, apart from comments: the results of the plugin are the same.

### Examples
- `cocomo/shear.py` (new): SOD1 in a double Couette flow, between two `DensityVelocity` faces along z that move along
  x in opposite directions, with no restraint. The fluid starts with the linear profile of the faces and the protein
  where the flow is at rest; by default water at 298 K, a fluctuating fluid and the centred drag, faces at 0.5 nm/ps.
  The script refuses faces faster than Mach 0.1 of the lattice and recommends 1 nm/ps at most (Mach 0.035). It writes
  the centre of mass with the velocity of the flow at its height, the rotation of the protein (quaternion and angle
  accumulated about y) and the profile of the fluid; checkpoints and `--restart` as in `diffusion.py`; with `--vtk N`
  the fluid and the beads in VTK files for ParaView every N steps. `--profile N` counts steps, like the other
  intervals (default 10000, 100 ps): in the first version on `main` it counted reports, a profile every 1 ns, and a
  shorter run wrote none. Tests
  `test_shear_profile`, `test_shear_refuses`, `test_shear_restart` and two cases of `test_example_runs`.

- `cocomo/poiseuille.py` (new): SOD1 in a Poiseuille flow, a channel between bounce-back walls (one solid plane in
  a periodic lattice) driven by a uniform acceleration of the fluid. The script takes the speed at the centre line
  and computes the acceleration; the fluid starts with the exact steady profile of the scheme, parabola and slip of
  the walls, and the protein on the centre line or `--position` nm away from it. The temperature of the beads is
  measured relative to the imposed flow. Same outputs, limits on the Mach number, checkpoints and VTK files as
  `shear.py`, whose reporters it uses. Tests `test_poiseuille_profile`, `test_poiseuille_refuses`,
  `test_poiseuille_restart` and two cases of `test_example_runs`.

- `cocomo/shear.py` and `cocomo/poiseuille.py`: `--wall-potential wca|hertz`, with `--wall-epsilon` and
  `--wall-sigma`, adds a repulsive potential of the faces (shear) or of the walls (Poiseuille) on every bead, an
  OpenMM `CustomExternalForce` with the coordinate folded into one period of the box: WCA, impenetrable, or Hertz,
  soft. The default, `none`, gives the same runs as before. The open faces neither reflect nor push back the
  particles, so in `shear.py` this is the way to keep the protein inside. `api_reference.md` has a new section, "A
  wall potential for the particles", with the formulas and the force for two open faces. Test
  `test_wall_potential` (energy and force against the formulas, also for periodic images) and two cases of
  `test_example_runs`.

- Several proteins in one structure, each folded protein with its own elastic network, in `cocomo/diffusion.py`,
  `cocomo/kick.py`, `cocomo/shear.py` and `cocomo/poiseuille.py`. `--domains FILE` gives the folded domains of every
  chain, one line per chain in the order of the PDB file: pairs `FIRST LAST` separated by commas, in residue numbers
  counted from 1 inside the chain, or `-` for a chain without folded domain; the scripts convert them to the
  numbering of the whole structure and check them (number of lines, domains inside their chain, no overlaps).
  `--enm-domains FILE` gives other domains to the elastic network. The elastic network joins only beads of the same
  domain, so it never joins two chains. `--surface` takes one file for the structure or one per chain, with `-` for
  a chain without folded domain. `kick.py`, `shear.py` and `poiseuille.py` take `--pdb` and `--surface` too. With
  several chains `diffusion.py` writes the centre of mass of every chain (`<prefix>_com_<k>.txt`) and `shear.py` and
  `poiseuille.py` the motion of every chain (`<prefix>_motion_<k>.txt`). New functions of `cocomo2.py`:
  `chain_ranges()`, `read_domains()`, `read_surfaces()`, `folded_domains()`; `exposure()` refuses a residue without
  surface in a domain. Documented in `examples/README.md` (Several proteins in one structure) and in the text of
  the scripts. Tests `test_read_domains`, `test_read_surfaces` and `test_several_chains` (three chains, all four
  scripts). With a single chain the runs are those of before.
- The four COCOMO2 scripts follow the same rules for the domain options, written in `examples/README.md` (Folded
  domains in the scripts, with the default domains of every script and preset): `--domain` alone sets both the
  exposure scaling and the elastic network, `--enm-domain` alone keeps the default exposure. In their first versions
  `shear.py` and `poiseuille.py` kept the elastic network on 2-109 with `--domain` alone and removed the exposure
  scaling with `--enm-domain` alone. `kick.py` prints its domains, as the other scripts. Test `test_domain_rules`.

### Documentation
- The documentation, the examples and the comments of the code describe and validate the plugin on its own: exact
  solutions, theory, agreement between the platforms, and the stochastic tests and protein runs of this plugin.
  `docs/validation.md` keeps these results only; `CONTRIBUTING.md` lists the algorithm with its sections in
  `docs/theory.md`, and reference values are exact solutions, theory or independent codes.
- A broken link of `examples/README.md` to `docs/validation.md` is fixed.

### Tests
- `testMovingFaceFluctuations` (C++, all platforms): a fluctuating fluid between two `DensityVelocity` faces moving
  at -1 and +1 nm/ps has the linear mean profile of the faces, and the planes of the faces are at equilibrium
  around it (momentum along the flow and across the faces, density).

## 0.6.5 (2026-10-29)

The viscosity and the temperature as the inputs of every example and of the documentation; the protein kick aligned
with the diffusion example, with SOD1, a fluctuating fluid and kicks at a temperature averaged over seeds; the surface
file of a protein from its all-atom structure (`examples/cocomo/surface.py`); the corrections of a test of the
tutorial. The C++ code of the plugin is that of version 0.6.0 (only comments of `LBMForce.h` change).

### Examples
- Every simulation script in `examples/` takes the viscosity in physical units (`--viscosity`, nm²/ps) and prints
  the relaxation time of the lattice that the plugin computes from it. `particle/uniform_flow.py`,
  `particle/thermal.py` and `cocomo/kick.py` took the relaxation time (`--tau`) instead; their default viscosities,
  15, 15 and 1.5 nm²/ps, give the same relaxation time, 1, and the same runs, bit for bit.
- Every simulation script has `--temperature`, in K, which it sets on `LBMForce` and, with `--no-lb`, on the
  Langevin integrator. The two kick examples and `particle/uniform_flow.py` ran with the `NVE` coupling scheme without
  saying at which temperature; they now run at `--temperature 0` by default: at zero temperature there is no random
  force and no fluctuation of the fluid, while the drag stays, and the runs are the same as before, bit for bit.
  Above zero the beads receive the random force of the coupling. `fluid/initial_state.py` has a fluctuating fluid
  above zero temperature.
- The tutorial (exercise on the viscosity), the installation guide (output of the first example) and
  `examples/README.md` (options `--viscosity` and `--temperature`) follow.
- `cocomo/diffusion.py`: `--domain` alone sets both the residues whose nonbonded terms are scaled by their exposure
  and the residues joined by the elastic network, so that a new protein gets one folded domain for both; with
  `--enm-domain` the two ranges can still differ. The SOD1 presets keep 1-108 and 2-109, the ranges of the original
  scripts, and the same runs.
- `cocomo/kick.py` has the options of `diffusion.py` that it lacked: `--box` (in nm, besides `--nodes`), the preset
  `sod1` with `--domain` and `--enm-domain`, `--seed` and `--fluid-fluctuations`. Above zero temperature
  `--equilibration N` equilibrates beads and fluid at T before the kick, and `--repeats N` averages N independent
  kicks, with the standard error of vx in a last column. The defaults give the same output as before, bit for bit
  (at zero temperature; above zero the old script had no fixed seed). Tests `test_kick_repeats` and new cases of
  `test_example_runs`.
- `cocomo/surface.py` (new) computes the surface file of a protein from its all-atom structure: the solvent
  accessible surface of each residue in nm², by the method of Shrake and Rupley with the radii of Bondi and a probe
  of 0.14 nm, with numpy only. It stops at an atom that is not a chemical element, so that a coarse-grained file
  gives an error. `--chain` keeps some chains of a structure with several copies of the protein. Tests `test_surface_exact_cases` (an isolated atom, two overlapping spheres against the exact
  spherical cap, a buried atom) and `test_surface_script`.
- `examples/README.md` and `exposure()` in `cocomo2.py` say what the surface file of a protein holds: the solvent
  accessible surface of each residue in nm², computed from the all-atom structure with atomic radii, as in COCOMO2.
  `ubiquitin.surface` is such a file; `sod1.surface` was computed from the coarse-grained structure (one sphere of
  0.2 nm per bead), and the SOD1 presets use it.
- `particle/thermal.py` accepts `--particles` as a second name for `--beads`, and `particle/kick.py` the preset
  `particle` for `bead`: the same runs. The documentation keeps "bead", the usual word of coarse-grained models, and
  defines it in the glossary and in the tutorial: a coupled particle, one per amino acid in the protein examples.
- `fluid/initial_state.py` prints a third column, the relative difference between the measured amplitude of the wave
  and its decay $`U\exp(-\nu k^2 t)`$.

### Documentation
- Tutorial, after a test by a user: the kick of Lesson 1 runs for 300 steps on the small box (`--steps 300`), which
  gives a cleaner plot in a few seconds; Lesson 2 says that the bead has the mass of one cell of fluid and that
  `--cells 100` makes it a hundred times heavier; Lesson 3 uses `--removal 1` throughout (with many beads, all
  started along $`x`$, the total momentum is otherwise kept and the whole system drifts, which adds about 4% to the
  temperature measured in the box), says that the one-bead run is only qualitative (two relaxation times from a
  cold start: about 250 K, with a scatter of about 50% between seeds, the same on every platform) and that the
  beads have no interaction potential but are coupled through the fluid; Lesson 4 describes the third column of
  `fluid/initial_state.py`.
- The viscosity and the temperature are the inputs that the documentation asks for. Every complete script of the
  user guide sets `setKinematicViscosity()` and `setTemperature()` (0 K where it runs without noise), with the same
  results as before. The API reference (introduction, viscosity, coupling scheme, temperature), the getting-started
  page, the lattice page (quick recipe, relaxation time), the tutorial, the glossary and `docs/theory.md` (units)
  say that the viscosity, in nm²/ps, and the temperature, in K, are to be given in every script, that the relaxation
  time and $`k_BT`$ in lattice units are computed from them and are not inputs, that a run without noise is a run at
  0 K rather than one with the `NVE` scheme, and that $`\tau`$ is brought into its range with the lattice spacing and
  the time step, not with the viscosity. The comments of `setKinematicViscosity()` and `setTemperature()` in
  `LBMForce.h` say the same; the compiled code does not change.

### Tests
- `test_zero_temperature_is_nve` (`python/tests/TestLBMForce.py`): the Euler-Maruyama scheme at zero temperature, with
  or without fluid fluctuations, gives the run of the NVE scheme bit for bit, with both drags; the examples rely on it.
  `python/tests/TestExamples.py` also runs the examples with `--viscosity` and `--temperature`.

## 0.6.4 (2026-10-14)

The units of the output files written in the user guide and in the diffusion example. The C++ code of the plugin is
that of version 0.6.0.

### Documentation
- `examples/cocomo/diffusion.py` and `examples/README.md` give the units of the trajectory: the DCD file has the
  positions in Å, as in every DCD file, wrapped into the box; the centre of mass in `<prefix>_com.txt`, which
  `msd.py` reads, is in nm and not wrapped.
- `docs/user_guide/getting_started.md`, Units: the units of the output files. Those of the plugin are in OpenMM units
  (the particles of `LBMVTKReporter` in nm); the DCD and PDB files of OpenMM's reporters have the positions and the box
  in Å, and these reporters wrap each molecule into the periodic box. The API reference of `LBMVTKReporter` points
  there.

## 0.6.3 (2026-10-13)

The viscosity of the SOD1 examples described as what it is, five times that of water, and the thermalization and the
diffusion validated at the viscosity of water. The C++ code of the plugin is that of version 0.6.0.

### Documentation
- The viscosity of the SOD1 presets of `examples/cocomo/diffusion.py`, 5.0175 nm²/ps, is described as what it is,
  five times the viscosity of water at 20 °C: `docs/theory.md`
  called it a water-like fluid and the tutorial a protein in water. The script, `examples/README.md` and the API
  reference say how to pass the viscosity of water (0.893 nm²/ps at 25 °C, 0.696 nm²/ps at 37 °C), in physical units,
  which the plugin converts to the relaxation time.
- `docs/validation.md`, Temperature of SOD1 with a fluctuating fluid: the same runs at the viscosity of water, at 298 K
  and 310 K. The centred drag with the fluctuating fluid gives the set temperature to the beads and to the fluid, as
  at five times the viscosity, and the protein diffuses 3 to 6 times faster (11 to 22 Å²/ns). Without fluid
  fluctuations the beads are colder (19.5% below the set temperature with the centred drag, 6.5 to 7% with the
  explicit drag) and the diffusion coefficient is about twice $`k_BT/(M\gamma)`$.
- `docs/validation.md`, Stochastic tests T2, T6, T7: T2 and T6 with the fluctuating fluid at the viscosity of water
  ($`\tau`$ = 0.56 to 0.74), with the self-mobilities of both drags at $`\tau = 0.62`$. The centred drag gives the set
  temperature and the Einstein relation with its own self-mobility within 2.7%, as at $`\tau = 1.10`$; the
  hydrodynamic contribution to the diffusion coefficient is 2.9 times its value at five times the viscosity.

## 0.6.2 (2026-10-12)

The temperature of the fluctuating fluid in the diffusion example, its validation on SOD1 at 298 K and 310 K, the
temperature of the beads in the examples from the reporter of the plugin, and the whole documentation proofread. The
C++ code of the plugin is that of version 0.6.0.

### Changed
- The examples take the temperature of the beads from the reporter of the plugin, `openmmlbm.LBMTemperatureReporter`,
  which gives the right temperature for the drag scheme (`docs/theory.md`, section 2), instead of computing it
  themselves: `examples/cocomo/diffusion.py` (`<prefix>_temperature.txt` with step, time and temperature; OpenMM's
  log without temperature), `examples/particle/thermal.py` (`<output>_temperature.txt`, and its mean at the end) and
  the recipe Temperature of coupled particles of the user guide.
- `openmmlbm.LBMTemperatureReporter` writes its header only at the start of a file, so that a file opened for
  appending is continued (a restart).

### Added
- `examples/cocomo/diffusion.py --fluid-fluctuations` writes `<prefix>_fluid_temperature.txt`, the temperature of the
  fluid every 10 reports from the velocities of the nodes, and prints its mean at the end of the run.

### Documentation
- `docs/validation.md`, Temperature of SOD1 with a fluctuating fluid: the temperature of the beads and of the fluid
  with the preset `sod1-g30` (friction 30/ps), for both drags with and without fluid fluctuations, at 298 K and
  310 K; `examples/README.md` summarizes it, and the tutorial has an exercise with the fluctuating fluid.
- The whole documentation proofread: corrected references to sections, statements that did not match their tables or
  the code (the speeds of the centred drag, the temperatures of the centred drag in the temperature example, the
  Mach number computed from $`\mathbf j/\rho`$, one sort key per particle only with the three-point and `Keys`
  stencils), typos and consistent spelling.

### Fixed
- `examples/cocomo/diffusion.py`: with the centred drag the temperature of OpenMM's log and of the summary at the end
  was that of the full step, too low: 276 K instead of 310 K with the preset `sod1-g30` and a fluctuating fluid. It
  now comes from the reporter of the plugin (Changed).

## 0.6.1 (2026-10-12)

A correction of the documentation of the Guo forcing; the code is that of version 0.6.0.

### Documentation
- `docs/theory.md`, section 1: the regularized collision is now derived from the BGK update with Guo forcing, with the
  non-equilibrium part $`f^{\mathrm{neq}} = f - f^{\mathrm{eq}} + S/2`$ of accLB and LBFAST. Half of the forcing sits
  in the second-order non-equilibrium Hermite coefficient, so the forcing enters the second moment with weight
  $`1 - \omega/2`$, as in the BGK form; the text said only that the prefactor 1/2 gives the right momentum. The section
  also says how the plugin computes $`\Pi^{\mathrm{neq}}`$, with the equilibrium at $`\mathbf j/\rho`$: this holds
  the half forcing, up to a term $`\mathbf F\mathbf F/(4\rho)`$ quadratic in the force, and points to the Poiseuille
  flows driven by a body force that check the forcing. The code is unchanged.

## 0.6.0 (2026-10-12)

A faster coupling through the three-point and `Keys` stencils on the GPU platforms. The results are those of version
0.5.1 bit for bit, except rounding differences of the three-point stencil with the explicit drag on CUDA (Changed).

### Changed
- GPU platforms, three-point and `Keys` stencils: the coupling sorts one key per particle, from the brick of $`4^3`$
  nodes of the lattice that holds the first node of its stencil, instead of one key per node of its stencil (27 and
  64 per particle), and builds from them the segments of the nodes, the slots that fall on each node in particle order
  (`docs/architecture.md`, The sort of the coupling and the segments of the stencils). OpenMM's sort of $`3.6\cdot10^6`$
  keys took most of the cost of the coupling with `Keys` and many particles. With 512 copies of SOD1 (56320 beads) on
  one A100 the step is 41% shorter with `Keys` and the explicit drag (5.50 to 3.24 ms), 24% with the centred drag, 24%
  and 14% with the three-point stencil; on four A100s 7% to 29% shorter (`docs/validation.md`, Performance of the
  domain decomposition). The trilinear stencil keeps one key per slot, which is faster for its 8 slots. The sums run
  in the same order as before: the results are the same bit for bit with OpenCL, and with CUDA except the three-point
  stencil with the explicit drag and the Euler-Maruyama scheme, with or without fluid fluctuations, whose results
  differ by rounding (in double and mixed precision only the fluid, by up to $`2.6\cdot10^{-18}`$ in the populations;
  cause not identified).

### Documentation
- `docs/architecture.md`, The sort of the coupling and the segments of the stencils: why the coupling sorts, how the
  cost of the sort has shaped the coupling since version 0.1.0, the kernels that build the segments, the designs tried
  before them with their costs, and the two ways (one key per slot or per particle).
- `docs/validation.md`: the comparison with version 0.5.1 bit for bit, the domain decomposition on four GPUs and on
  two nodes, and the timings of the stencils against version 0.5.1.

## 0.5.1 (2026-10-11)

A faster domain decomposition with coupled particles; the results are those of version 0.5.0 bit for bit.

### Changed
- Domain decomposition with coupled particles at the nearest node: in a lattice step the sum of the coupling forces
  over the ranks runs on the host while the GPU collides the interior of the block, instead of right after the
  coupling with the GPU waiting. The results are the same bit for bit. With $`10^5`$ particles on four NVIDIA A100
  GPUs, $`256^3`$ nodes: 3.5 to 3.6 ms per step before, 3.0 to 3.1 after (`docs/validation.md`, Performance of the
  domain decomposition).

## 0.5.0 (2026-10-11)

Interpolation stencils of the particle-fluid coupling (trilinear, three-point and Keys) on every platform, with one
domain and with the domain decomposition; open faces with both the density and the velocity imposed; with a
fluctuating fluid, regularized walls and the new faces exactly at equilibrium, and `Density` faces refused. With the
nearest node, the default, the results of version 0.4.0 are unchanged bit for bit, except fluctuating runs with
regularized walls (Changed).

### Added
- Interpolation stencils of the coupling, `setInterpolationStencil()`/`getInterpolationStencil()` with
  `NearestNode` (the default, unchanged bit for bit), `Trilinear`, `ThreePoint` and `Keys` (`docs/theory.md`,
  section 9): with both drag schemes, periodic and open faces on every platform, with one domain and with the
  domain decomposition. Solid nodes of a stencil count as a wall at rest. Along an axis with open faces a stencil
  stops at the last nodes, which take the weights of the nodes beyond the faces (momentum conserved, linear fields
  interpolated exactly only away from the faces), and a node that appears in several slots of a stencil (open faces,
  or a periodic axis shorter than the stencil) gets the sum of their weights, so that the self weight in the diagonal
  of the centred drag is that of the distinct nodes. On the GPU platforms the reactions of the stencils are
  summed per node in particle order through sorted keys, one per node of every stencil, without atomic operations,
  one thread per node from a list of the segments of the sorted keys, and agree with the Reference platform to
  rounding.
  With the centred drag, particles whose stencils share nodes are solved together by conjugate gradients. With the
  decomposition the ranks exchange a coupling halo of one or two layers (on the GPU platforms the arrays of the block
  hold two layers of halo with Keys), and the result is that of one domain bit for bit. The self-mobility of every stencil agrees with the linearized calculation within 0.0004. Serialization version
  9 and checkpoint version 6 with the stencil (older ones load with the nearest node). The warning for
  $`\tau > 1.7`$ with the explicit drag is not printed with the three-point stencil, whose self-mobility stays
  positive, and the warning on the temperature of the explicit drag with fluid fluctuations uses the self weight of
  the stencil averaged over a cell (8/27, 1/8 and $`(57/70)^3`$ for the trilinear, three-point and Keys stencils).
  Temperatures of the particles with every stencil and both drags, with and without fluctuations of the fluid,
  checked against the exact stationary state of the linearized lattice and in the stochastic tests T2, T6 and T7;
  with the centred drag in the fluctuating fluid they are exact (`testStencilCanonicalTemperature`).
- Open faces of a new type, `LBMForce.DensityVelocity`: the fluid beyond the face has both the density of
  `setFaceDensity()` and the velocity of `setFaceVelocity()` (a reservoir), rebuilt as on a `Velocity` face with
  the density of the face instead of the mass balance; on edges and corners it counts as a `Velocity` face and also
  gives its density (`docs/theory.md`, section 1). On every platform, with one domain and with the domain
  decomposition.

### Changed
- Fluctuating fluid: the rebuilt populations of regularized walls take the random part of a node at equilibrium
  (density, momentum, stress and ghost modes), correlated with the random part of the collision of their own node,
  instead of the random part of a collision, and so do those of the new `DensityVelocity` faces; the fluid next to
  them is then exactly at equilibrium for $`0.586 \le \tau \le 3.41`$ (`docs/theory.md`, section 7, derivation
  checked with an exact linear model of the step). Before, the momentum of the first fluid node along a regularized
  wall was 4.6% cooler. Runs without fluctuations, and fluctuating runs without these boundaries, are unchanged bit
  for bit. A warning is printed outside that range of $`\tau`$.
- Fluctuating fluid: `Density` faces are an error with fluid fluctuations (`setFluidFluctuations(True)`, at any
  temperature) when the Context is created. A `Density` face copies the velocity of its node, fluctuations included,
  into the populations it rebuilds, and an exact linear model of the step shows that then no random part keeps the
  fluid next to it at equilibrium (`docs/theory.md`, section 7); the coupled particles near it were up to 8% hotter.
  Use `DensityVelocity` faces, whose fluid is at equilibrium, or `Velocity` faces. Runs without fluctuations are
  unchanged.

### Fixed
- Tests: a range-based `for` loop read the velocities of a temporary `State` already destroyed
  (`testRepeatedForceEvaluation`), which made its tolerance depend on undefined memory.
- GPU platforms: the sort of the coupling keys could take most of a step with many coupled particles, from version
  0.1.0: OpenMM's sort chose its buckets from 64 keys at fixed intervals of the array, which is in particle order, and
  with the beads of 512 copies of a protein in order all the samples came from one layer of copies and 97% of the keys
  went into one bucket, sorted by a single work group (8.7 ms per step on an A100, 7.4 of them in the sort). The keys
  are now sorted by a permutation of their node, which spreads them over their range, with buckets of equal width
  (1.3 ms per step); the results are the same bit for bit (`docs/theory.md`, section 2, and `docs/validation.md`,
  Performance of the domain decomposition).
- Tests: the coupling tests at 300 K ran with a random seed chosen by the platform, so `testMomentumConservation`,
  which checks that a particle has crossed the periodic boundary after 50 steps, failed about once in $`10^4`$ runs: the crossing is 4.1 standard deviations of the random displacement away with the
  explicit drag (measured with $`2\cdot10^4`$ to $`4\cdot10^4`$ repetitions of the test on each of the Reference, CUDA and OpenCL
  platforms, with the same distribution on all of them).  The Systems of the coupling tests now have a fixed seed.

### Documentation
- `docs/validation.md`, Temperature near open faces: with the fluctuating fluid and the centred drag the coupled
  particles near `Velocity` faces have the set temperature with every stencil; near a `Density` face they are up to 8%
  hotter within four nodes, with the nearest node as well; without particles the fluid next to a `Density` face is
  hotter too, mostly in its velocity across the face (+55% on the plane of the face, +6% on the next), a limitation of
  the open faces since version 0.3.0 (`docs/user_guide/api_reference.md`, Open faces); `Density` faces are now an
  error with fluid fluctuations (Changed).
- `docs/user_guide/interpolation.md`: the interpolation stencils step by step, with their weights written out.
- `docs/theory.md`, new section 9: the interpolation stencils of the coupling (trilinear,
  three-point and Keys kernels; interpolation of the node velocity and spreading of the reaction with the same
  weights; conservation of momentum and angular momentum; fluctuation-dissipation balance, exact for the centred drag
  in the fluctuating fluid; the centred drag as a linear system; self-mobility), and `docs/validation.md`,
  Interpolation stencils, with the measured self-mobility and temperatures.
- The documentation revised against the code: serialization and checkpoint versions, files, kernels and tests of the
  stencils, random numbers of the boundary nodes, warnings, error messages and the cases of the tests.

## 0.4.0 (2026-10-09)

Decomposition of the lattice over MPI ranks, one GPU per rank, on every platform: the fluid is divided among the
ranks, the particles are replicated on every rank, and the files of checkpoints and of the fluid are written by all
the ranks together. Without the decomposition the algorithm is that of version 0.3.0; the fixes are listed below.

### Added
- Decomposition of the lattice over MPI ranks: CMake option `OPENMM_LBM_MPI` (off by default; only the MPI C API,
  in `openmmapi/src/LBMDecomposition.cpp`; the summary of `cmake` ends with `MPI: yes (MPI x.y)` or `MPI: no`),
  `setDomainDecomposition()`/`getDomainDecomposition()` (a 0 lets MPI choose, with the most domains along z, then y,
  since dividing x costs more on the GPUs), `isMPIAvailable()`, `getMPIRank()`/`getMPISize()`/`getMPILocalRank()`
  (`openmmlbm.mpiRank()` and the like in Python), serialization version 8 with the decomposition. Without MPI, or
  with one domain, nothing changes. The user guide has a new page, `docs/user_guide/parallel.md`.
- Reference platform: the fluid, the walls and the open faces with more than one domain (`docs/theory.md`, section 8):
  each rank advances the nodes of its block and exchanges the populations streamed between blocks, overlapping the
  exchange with the collision of the interior of the block; identical bit for
  bit to one domain without the removal of the fluid momentum (`python/tests/mpi_decomposition.py`).
- Reference platform: coupled particles with more than one domain. The particles are replicated on every rank; the rank
  of the nearest node computes the coupling force, and the forces are summed over the ranks (exact). The reflection at
  the walls is done by every rank, and its momentum counted once. Identical bit for bit to one domain at T = 0, with
  both drag schemes. Checks that stop every rank together: the same platform and precision on every rank, identical
  copies of the particles (a hash of positions and velocities, at the first step and then with the period of the Mach
  number check); an `AndersenThermostat` or a Monte Carlo barostat is refused with more than one domain. With more than
  one domain the warnings of the Context are printed by rank 0 only. `setParticleCopiesCheck()` turns the comparison of
  the copies off (on by default; serialized in version 8). With more than one MPI rank the Python module aborts every
  rank (`LBMForce.abortMPI()`, `MPI_Abort`) after printing an uncaught exception, so that an error on one rank does not
  leave the others waiting.
- Fields and state of the fluid with more than one domain: `getLocalDomain()`; `getFluidFields()`, `getFluidState()`
  and `setFluidState()` work on the domain of the rank, and gather the whole lattice on rank 0 or set it from rank 0
  only on request (`gather=True`, `scatter=True`); `getFluidFields(halo=True)` adds a layer one node thick around the
  domain, filled for the fields whose halo is exchanged at the end of every step (`setDensityHaloExchange()`,
  `setVelocityHaloExchange()`, off by default, serialized in version 8) and NaN otherwise. With one domain the new
  arguments change nothing else, and the halo of an exchanged field comes from the lattice across the periodic
  boundaries (NaN beyond the open faces).
- CUDA, OpenCL and HIP platforms: the fluid, the walls and the open faces with more than one domain, one GPU per rank.
  Each rank stores only its block and a layer of halo nodes along the divided axes; the populations pushed into the halo
  are packed on the device, sent with non-blocking MPI calls while the interior of the block collides, and unpacked into
  the blocks of their owners: on the CUDA platform with CUDA-aware MPI from device to device between the ranks of a node
  (over NVLink), through the host between nodes and on the other platforms. Identical bit for bit to one domain on the
  same platform and precision without the removal of the fluid momentum. Without the decomposition the arithmetic and
  the kernels do not change. Coupled particles as on the Reference platform: the rank of the nearest node computes the
  coupling force, the forces are summed over the ranks, and the CUDA and HIP platforms need the property
  `DeterministicForces`; the copies of the particles are compared over the ranks as on the Reference platform. The
  exchange of the halo of the density and the velocity: the device copies the moments of the nodes to send, and the host
  computes their fields as `getFluidFields()` does and sends them, so that the copies are identical bit for bit. The
  kernels of every platform give the fields and the state of the domain of the rank only (with its halo on request), so
  a rank holds those of the whole lattice only when they are gathered on it.
- With `OPENMM_LBM_MPI`, the test `TestMPIReferenceLBMForce`, which `ctest` runs under `mpiexec` with two ranks.
- The fluctuating fluid with more than one domain validated statistically (`docs/validation.md`): variances and spectra
  of the fluctuations as with one domain, no difference at the planes of the borders of the blocks (within 2e-4 of
  their value), independent random numbers on the ranks, and the temperature of coupled particles that cross the
  domains unchanged. `python/tests/mpi_decomposition.py` checks the independence of the ranks.
- Checkpoint files that any decomposition can load: `saveCheckpointFile()` and `loadCheckpointFile()`. One file for all
  the ranks, written and read with collective MPI-IO, each rank the populations of its domain at their place in the
  lattice, with the particles and, for every rank, its OpenMM checkpoint and its part of the state of the force.
  Loaded with the same decomposition the run continues bit for bit; with another one, another number of ranks or one
  domain, the fluid is restored exactly, the particles exactly in double precision and to float rounding in mixed and
  single precision (OpenMM keeps the positions in float), and the random numbers continue from the generators of the
  new Context. With one domain no MPI is needed, and the file can be continued with several domains.
  `openmmlbm.saveCheckpoint()`, `loadCheckpoint()` and `LBMCheckpointReporter` use it with more than one domain; with
  one domain they write and read the same files as before. `LBMForce.createCheckpoint()` (the state of one domain)
  gives an error with more than one domain.
- `LBMVTKReporter` with more than one domain: the files of the fluid are the same as with one domain, written together
  by all the ranks with MPI-IO (`writeFluidFile()`), and rank 0 writes the particles and the list of files.
- CUDA platform with more than one domain and CUDA-aware MPI (above): between nodes the populations go through the
  host, which was faster, and `OPENMM_LBM_DEVICE_MPI=0` makes them go through the host also within a node. Only the
  first Context of a process uses CUDA-aware MPI (the MPI library binds these transfers to the CUDA context of the
  first one). The populations exchanged through the host are in their own precision and without copies on the host.
  `devtools/benchmark_decomposition.py` measures the time per step (`docs/validation.md`), also with coupled particles
  (`--particles`, `--centered`).
- A job of the continuous integration builds with MPI and runs the decomposition on CPUs (Reference and OpenCL, two
  to eight ranks); the decomposition on GPUs is tested by hand before every release (`CONTRIBUTING.md`).
- With fluid fluctuations at a temperature above zero, the Context prints $`k_BT`$ in lattice units and the thermal
  Mach number $`\sqrt{3k_BT}`$ when it is created, and warns if $`k_BT`$ exceeds 1/3000, the largest value validated
  (`docs/theory.md`, section 7, Size of the fluctuations).

### Changed
- The preset `fabio-g30` of `examples/cocomo/diffusion.py` (SOD1 in a box of 30 nm, friction 30/ps) is now called
  `sod1-g30`.
- `LBMVTKReporter` writes the density and the velocity of the fluid in two files, `<prefix>_density_<step>.vti` and
  `<prefix>_velocity_<step>.vti` (each with the solid nodes, so that it opens alone), instead of one
  `<prefix>_fluid_<step>.vti`; `density=False` or `velocity=False` leaves one of them out (`fluid=False` both). The
  values are the same as before, byte for byte.

### Fixed
- All platforms: a lattice of more than 2147483647 nodes, or a domain whose 19 populations have $`2^{31}`$ entries or
  more (more than 113025455 nodes, for example $`512^3`$ on one GPU), overflowed the 32-bit indices of the plugin; on
  the GPUs the Context failed with `CUDA_ERROR_OUT_OF_MEMORY`. Such a lattice is now an error that names the limit
  when the Context is created (`test_lattice_too_large`). Affected since version 0.1.0.
- With the domain decomposition on several nodes, UCX printed hundreds of errors (`cudaHostUnregister() failed`,
  `failed to dereg from md[3]=cuda_cpy`) at the end of every run, after the work was done: MPI was finalized at the
  exit of the process, after OpenMM had destroyed the CUDA contexts in which UCX had registered the host buffers of
  the exchange. The Python module now finalizes MPI, if the plugin initialized it, as soon as the script ends.
- CUDA, OpenCL and HIP platforms: a lattice whose populations take more than 2 GB on one GPU (more than 14.1 million
  nodes in mixed and double precision, 28.3 million in single precision, for example $`256^3`$) failed when the
  Context was created, with `CUDA_ERROR_INVALID_VALUE` on CUDA: OpenMM computes the size of an upload as an `int`.
  The populations are now uploaded in parts. Affected since version 0.1.0.
- Reference platform: on the nodes of `Density` faces the velocity of the node used to rebuild the populations
  (along the face, and in the time filter across it) included the reaction of the coupled particles whose nearest
  node is a face node, while the CUDA, OpenCL and HIP platforms use $`(\mathbf j + \rho\mathbf g/2)/\rho`$, the
  velocity of `getFluidFields()`. The Reference platform now uses the same velocity: the rebuilt populations are
  those of a node beyond the face, on which the particles do not act. Runs without coupled particles on the nodes of
  `Density` faces are unchanged, bit for bit. `test_coupling_agrees_with_reference` has a case with open faces and a
  particle on a `Density` face.

### Documentation
- A new page of the user guide, `docs/user_guide/parallel.md`: when the decomposition pays, building with MPI, a
  complete script, job scripts for one and several nodes, the choice of the InfiniBand ports. With coupled particles
  and more than one domain `getState(getEnergy=True)` is a collective call, since the `VerletIntegrator` needs the
  forces for the kinetic energy: a `StateDataReporter` with the temperature must be on every rank.
- The documentation reviewed against the code: `docs/theory.md` section 8, `docs/architecture.md`, the API
  reference, troubleshooting (the errors of the decomposition and of the checkpoint files), `docs/validation.md`
  (every test file, the command lines of the MPI scripts, the cost of dividing x and of the coupled particles
  explained); the environment set up on the compute node after the session or the job has started; references to
  intermediate versions removed.
- `docs/theory.md` section 2: why the self-mobility of a coupled particle depends on the relaxation time. With the
  centred drag it is a steady solution of the discrete fluid, which a linearized calculation reproduces without any
  particle; a two-relaxation-time collision at a fixed combination of its relaxation times would make it independent
  of the relaxation time, while relaxing only the odd non-hydrodynamic moments of the regularized collision would not.
  Not implemented.
- The regularized walls and the open faces are the thread-safe boundary condition of M. Lauricella et al.,
  Phys. Fluids 37, 072111 (2025), appendix (introduced by A. Montessori et al., Phys. Fluids 36, 035171, 2024), a
  non-equilibrium extrapolation of Guo, Zheng and Shi written for the post-collision populations: cited in
  `docs/theory.md`, section 1, in the API reference, the glossary and `LBMForce.h`.
- Corrections after a review against the code: with regularized walls the wall lies on the solid nodes (comment of
  `setSolidNodes()`); the particles give momentum to the walls only through their reaction at solid nodes and
  their reflections, since the boundary nodes are fluid nodes (`getWallForce()`); the random numbers on the GPU
  platforms take 64 bytes per node and per boundary node; the random part of a rebuilt population has the
  amplitude of the density of the node; the mass balance of a face node next to a solid node; the direction of the
  velocity in the time filter of the `Density` faces; the definition of the errors of the two walls and the
  density in the middle of the duct in `docs/validation.md`; comments of the code that still described the
  boundary nodes of the first version.
- The formulas of the documentation (`README.md`, `CHANGELOG.md`, `docs/`, `examples/README.md`) are written in
  LaTeX math that GitHub renders (inline formulas, and display formulas in `math` blocks or, inside list items,
  where GitHub shows a `math` block as code, in display style on a line of their own). Notation only: the content
  is unchanged.

## 0.3.0 (2026-10-08)

Thermal fluctuations of the fluid, regularized walls and open faces, on all platforms; VTK output from Python. With
the fluctuations off, periodic faces and the default bounce-back walls, runs on the Reference platform are
identical, bit for bit, to those of version 0.2.1 (walls, coupled particles, both drags, EM and NVE).

### Added
- Thermal fluctuations of the fluid, `setFluidFluctuations(true)`, off by default, on all platforms: the ghost-mode
  filtered fluctuating lattice Boltzmann model (J. Chem. Phys. 164, 194905, 2026) on the orthogonal D3Q19 basis of
  Lulli et al. (Phys. Rev. E 109, 045304, 2024). Every collision adds to the populations of each node a random part
  that conserves its mass and momentum, with the equilibrium variance on the six stress modes, which relax with
  $`\omega`$, and on the nine ghost modes, which relax with rate 1. The fluid fluctuates at the temperature of
  `setTemperature()`, also with the `NVE` scheme. The random numbers come from the generator of the force on the
  Reference platform and from OpenMM's generator on the CUDA, OpenCL and HIP platforms (64 bytes per node and per
  boundary node). Without fluctuations, or at zero temperature, the run is identical, bit for bit, to that of
  version 0.2.1. Serialization version 5 and checkpoint version 3 record the switch; older files are read without
  fluctuations. `docs/theory.md`, section 7. Validated on an NVIDIA A100 (`docs/validation.md`): with the centred
  drag the coupled particles have the set temperature, their velocity autocorrelation equals the response to a kick
  and their diffusion coefficient follows the Einstein relation; the explicit drag makes them too hot, by about
  $`\text{friction}\times\Delta t\times m/(2m_c)`$, so the documentation recommends the centred drag with the
  fluctuating fluid, and a warning on stderr gives this estimate when a Context is created with fluid fluctuations,
  the explicit drag, a friction and coupled particles with the `EulerMaruyama` scheme at $`T > 0`$. Close to
  $`\tau = 1/2`$ the fluctuating fluid is unstable ($`\tau \le 0.501`$ at $`k_BT = 1/3000`$ in lattice units). The
  bounce-back walls are in exact thermal equilibrium with the fluctuating fluid: they return the fluctuations they
  receive (thermal accommodation coefficient zero), and there is no accommodation parameter (`docs/theory.md`,
  section 7, Walls).
- `examples/cocomo/diffusion.py --fluid-fluctuations`.
- A test of the spectrum of the velocity fluctuations on all platforms (`testVelocitySpectrum`): the velocity of
  `getFluidFields()`, minus the mean velocity of each sample, is Fourier transformed and its longitudinal and
  transverse parts are compared with equipartition, at rest, in a uniform flow and with a body force.
- `openmmlbm.LBMVTKReporter`, a reporter for `openmm.app.Simulation` that writes the fluid (density and
  velocity, solid nodes) and the particles (positions, velocities, masses, coupled or not) in VTK files for
  ParaView, in OpenMM units (nm, Da/nm³, nm/ps), with a `.pvd` file for the series; `--vtk N` in
  `examples/cocomo/diffusion.py`. Each file records its units, in a comment at the top and in the field data
  array `units` ("density: Da/nm^3", ...), which ParaView shows in its Information panel.
- Regularized walls, `setWallScheme(LBMForce.Regularized)`, on all platforms (the default stays the bounce-back of
  version 0.2). The fluid nodes next to the solid nodes rebuild the populations that come from the solid nodes as
  those of fluid at rest on the solid node,
  $`f^{\mathrm{eq}}(\rho_b, 0) + (1 - \omega) f^{\mathrm{neq}}(\Pi^{\mathrm{neq}}\ \text{of the node})`$ + the Guo
  term, plus a random part of their own with a fluctuating fluid, with $`\rho_b`$ from the mass balance of the
  rebuilt links, so the mass is conserved exactly; the other populations, and the collision of these nodes, are
  those of any fluid node. The wall lies on the solid nodes (halfway with bounce-back). Both walls are second order;
  bounce-back is exact for Poiseuille flow at $`\tau = 7/8`$, the regularized wall at $`\tau = 1`$, and the
  bounce-back is about four times more accurate at the $`\tau`$ of water. With fluid fluctuations the fluctuations
  are at equilibrium from the second node on. A first version with the local regularized boundary condition of Latt
  was replaced: imposing the velocity of the wall on the boundary node put the fluctuations next to it 3 to 9%
  below equilibrium. Without the mass balance a fluctuating fluid lost half of its mass in 10000 steps
  (`docs/validation.md`). Serialization version 6 and checkpoint version 4 record the scheme; older files are read
  with bounce-back. `docs/theory.md`, section 1. Checkpoint version 5 also records the types of the faces, and
  refuses a Context with other faces; older checkpoints are read with periodic faces. Checkpoints and
  `setFluidState()` restart a run exactly with every combination of fluid fluctuations, walls and open faces.
- Open faces, `setFaceBoundary(face, LBMForce.Velocity | LBMForce.Density)` with `setFaceVelocity()` and
  `setFaceDensity()`, six independent faces, on all platforms: inlets, outlets, moving plates and
  flows driven by a pressure difference. As for the regularized walls, the nodes of a face rebuild the populations
  that come from beyond the face as those of fluid with the moments of the node and the velocity of a Velocity
  face ($`\rho_b`$ from the mass balance with the inflow, as in Zou and He) or the density of a Density face; the
  velocity or the density of a face holds one node beyond it. The Density faces filter their velocity across the
  face in time, which damps the staggered mode that the lattice otherwise keeps; a Density face used as an inlet
  is unstable at $`\tau \le 0.55`$ with a difference of density of 1%, so the documentation recommends a Velocity inlet
  at small $`\tau`$. The velocities and
  densities can be changed with `updateParametersInContext()`. Serialization version 7. With open faces the
  removal of the fluid momentum must be off. Examples: Couette flow and a duct driven by a pressure difference
  (`docs/user_guide/examples.md`).
- On the CUDA, OpenCL and HIP platforms the regularized walls and the open faces have the arithmetic of the
  Reference platform: the boundary nodes are found by the same code (`internal/LBMBoundaries.h`) and rebuilt by
  the kernel `applyBoundaries`, one thread per node, with four float4 of OpenMM's random numbers per boundary node
  for a fluctuating fluid. All the tests of the walls and of the faces run on every
  platform, and `test_fluid_agrees_with_reference` compares the GPU platforms with the Reference platform also
  with regularized walls and with open faces.

### Changed
- Build: the OpenMM library and the platform libraries are linked by their full path in `OPENMM_DIR`, for the
  plugin, the tests and the Python module, instead of `-lOpenMM` with the search path, in which the linker
  flags of an active conda environment (`LDFLAGS`) put the environment, which may hold another OpenMM, before
  `OPENMM_DIR`. CMake warns if the linker flags contain a folder with another OpenMM library, which the
  programs could load at run time. `make PythonInstall` builds the plugin library first. Section 12 of
  `docs/user_guide/installation.md` documents what CMake checks, the build options and their messages.
- Python: the setters with units (`setFluidDensity()`, `setKinematicViscosity()`, `setFriction()`,
  `setTemperature()`, `setBodyAcceleration()`, `setInitialFluidVelocity()`, `setFaceVelocity()`,
  `setFaceDensity()`) convert a `Quantity` to the unit of the method and raise `TypeError` if its unit does not
  convert. Before, OpenMM's typemaps stripped it in the MD unit system without a check, and a density in g/cm³
  became 1e-21 Da/nm³ without an error.
- The halfway bounce-back (`BounceBack` walls) is done by the fluid nodes next to the walls: after the streaming
  each of them takes back, in the opposite direction, the population that it built for a direction towards a
  solid node from its own moments, force and random part, instead of a pass over the solid nodes that wrote into
  their fluid neighbours. The results are identical bit for bit on all platforms and precisions
  (`docs/theory.md`, section 1; `docs/validation.md`, Walls).

## 0.2.1 (2026-10-07)

A fix of the build: CMake builds only the platforms that the OpenMM in `OPENMM_DIR` has. The physics and the
results are those of version 0.2.0.

### Fixed
- Build: a GPU platform is built only if the OpenMM in `OPENMM_DIR` has it, that is its header
  (`include/openmm/opencl/OpenCLContext.h`, `cuda/CudaContext.h`, `hip/HipContext.h`) and its library (in `lib` or
  `lib/plugins`), besides the toolkit that compiles it. Before, CMake looked only for the toolkit on the system, so with
  an OpenMM compiled from source without OpenCL, on a system with OpenCL, `cmake` succeeded and `make` stopped with
  `fatal error: openmm/opencl/OpenCLContext.h: No such file or directory`. Versions 0.1.0 and 0.2.0 are affected. The
  Python wrapper is built only if Python imports the OpenMM module, NumPy, setuptools and pip, SWIG is found, and OpenMM
  has its SWIG files and the headers of its plugins. CMake says why it leaves a part out and prints the list of what it
  builds; an option set to `ON` for a part that cannot be built stops `cmake` with an error, instead of the build. The
  tests of a platform that is not built are not built.

## 0.2.0 (2026-10-07)

The centred drag on all platforms, beside the explicit drag of version 0.1.0, which stays the default and is
unchanged bit for bit; and the fix of the repeated force evaluations on the GPU platforms, the known issue of
version 0.1.0.

### Added
- Centred drag, `setDragScheme(LBMForce.Centered)`, beside the explicit drag of version 0.1.0 (`LBMForce.Explicit`,
  the default, unchanged bit for bit). The drag compares the velocities of particle and fluid at the time of the
  force, the fluid velocity being the one that the collision puts in the equilibrium; the implicit system is solved
  in closed form for all the particles of a node, and conserves the total momentum exactly. It is stable for any
  friction, and its right temperature is that of the velocities of the State (half steps; `docs/theory.md`, section
  2). It requires `LBMForce` to be the last force of the System and no virtual sites. All platforms: on CUDA, OpenCL
  and HIP it runs in a `ForcePostComputation`, which reads the other forces at the end of the force evaluation; it
  costs 0 to 6% more than the explicit drag on an A100. With the fluid of this version, which has no thermal
  fluctuations, its particles are colder than with the explicit drag, the more so the larger
  $`\text{friction}\times\Delta t`$ and the bead mass in cell masses (SOD1 with COCOMO2: 7% below $`T`$ at 10/ps and
  16% at 30/ps, against 1 to 2%), while the diffusion coefficient is the same: the explicit drag stays the default,
  and the centred one is for the cases where the explicit drag is unstable (`docs/user_guide/lattice.md`, choosing
  the drag).
- `openmmlbm.LBMTemperatureReporter`: temperature of the coupled particles with the velocity that has the
  right temperature for the drag scheme.
- Option `--drag Explicit|Centered` in the examples with particles; section "Choosing the drag" of the user
  guide.
- Validation of the centred drag (`docs/validation.md`): stochastic tests T2, T6 and T7 (with the kick response
  of the same drag), SOD1 and the friction of 30/ps, 64 copies of SOD1 (7040 beads), energy budget, GPU
  platforms against the Reference platform.
- Serialization version 4 (the drag scheme; versions 1 to 3 are read with the explicit drag) and version 2
  of the checkpoint header of `LBMForce::createCheckpoint()` (the drag scheme; version 1 is read with the
  explicit drag, and a checkpoint is refused by a Context with the other drag scheme).

### Fixed
- CUDA, OpenCL and HIP: when OpenMM repeated the force evaluation of a step to enlarge the neighbour list of a
  nonbonded force (Systems of more than about 1250 atoms), the repeated evaluation applied the coupling force
  of the next step instead of that of the step, so particles and fluid received different momenta in that
  step (1.3e-2 of the momentum of the particles in the test that compresses 8000 particles). It now applies
  the force of the step again (`testRepeatedForceEvaluation`).

### Changed
- The warnings for $`\tau > 1.7`$ (small or negative self-mobility) and for $`\text{friction}\times\Delta t > 1`$
  are printed only with the explicit drag: with the centred drag the self-mobility is positive at every $`\tau`$ and
  the drag is stable for any friction (`docs/theory.md`, section 2; `testSelfMobilityWarning`,
  `testFrictionWarning`).
- README: the fluid is described as thread-safe; full name of Luis Enrique Coronas-Serna in README,
  `CITATION.cff` and the examples.
- `CITATION.cff`: the preferred citation is the article on openmm-lbm (in preparation), and the references
  are the ghost-mode filtered fluctuating lattice Boltzmann method (J. Chem. Phys. 164, 194905, 2026),
  LBsoft (Comput. Phys. Commun. 256, 107455, 2020) and the thread-safe lattice Boltzmann method (J. Comput.
  Sci. 74, 102165, 2023).
- `docs/theory.md` and `CONTRIBUTING.md` cite Kassen, Shankar and Fogelson (2022) for the sorting of keys
  and the segmented reduction of the per-cell reaction.
- `python/tests/TestEnergyBudget.py` takes the coupling force from the change of velocity of the bead, so
  that the budget holds for both drags.

## 0.1.0 (2026-10-07)

First release. A native OpenMM plugin (OpenMM 8.3 to 8.6) with a D3Q19 regularized lattice Boltzmann fluid
coupled to the particles by friction and random force (Euler-Maruyama, or NVE at zero temperature), solid
walls with momentum exchange, checkpoints of the fluid, on the Reference, CUDA, OpenCL and HIP platforms, with
deterministic and stochastic tests (equipartition, diffusion, velocity autocorrelation) and examples
(`docs/validation.md`). Tested on NVIDIA A100 with OpenMM 8.3.1 and 8.6.1,
and in continuous integration with every minor version from 8.3 to 8.6 and a HIP build.

### Added
- Plugin structure following the OpenMM example plugin: API, Reference platform, common implementation
  for CUDA, OpenCL and HIP, serialization, Python wrapper (`openmmlbm`), tests.
- `LBMForce` with an OpenMM-style API: grid size, fluid density and viscosity, friction, temperature,
  random seed, body acceleration, initial fluid velocity, fluid momentum removal, coupled particles;
  access to the fluid with `getFluidFields()`, `getFluidState()` and `setFluidState()`.
- Checks at Context creation: `VerletIntegrator`, rectangular box with cubic cells, $`\tau > 1/2`$, valid
  and distinct coupled particles with positive mass.
- Conversion between OpenMM and lattice units in one place (`LBMForceImpl`).
- Fluid storage in the "mixed" type of the platform; equilibrium initial state; device kernel for
  the density and momentum of the fluid.
- CMake check for OpenMM 8.3 or later; supported range 8.3 to 8.6. Tested on NVIDIA A100 against
  8.3.1 and 8.6.1 (Reference, CUDA, OpenCL, Python), and in CI against every minor version. With the
  CUDA forward-compatibility libraries on the library path, the NVIDIA OpenCL driver crashes
  intermittently while compiling kernels, also without the plugin: the OpenCL tests run without them.
- CMake check that SWIG has the version used for the OpenMM Python module.
- HIP platform compiled and linked against ROCm 6.3 (no AMD GPU available for tests yet).
- Fluid update on the Reference platform: moments, removal of the fluid momentum, regularized collision
  with Guo forcing (prefactor 1/2) and push streaming.
  The fluid advances once per integration step, triggered by `updateContextState()`; other force
  evaluations do not advance it.
- Stability checks (`docs/theory.md`, section 6): Mach number of the fluid checked every N steps
  (`setMachCheckFrequency()`, default 100) against a limit (`setMachNumberLimit()`, default 0.3), with an
  exception above it; `getFluidMachNumber()`; warning at Context creation for $`\tau`$ outside [0.505, 2];
  `getLatticeParametersInContext()`; CMake option `LBM_DEBUG` for debug diagnostics. Serialization
  version 2 stores the new parameters and still reads version 1.
- Solid nodes set at run time (`setSolidNodes()`) with halfway bounce-back, on the Reference platform;
  stored in the serialization. The Poiseuille profile matches the exact solution of the scheme.
- Fluid tests (`tests/TestLBMFluid.h`): steady uniform flow, conservation of mass and momentum, body
  force at lattice densities 0.98, 1 and 1.02, timing of the momentum removal, viscosity from the decay
  of a shear wave, queries that must not advance the fluid. See `docs/validation.md`.
- User guide (`docs/user_guide/`): getting started, the lattice and the choice of the parameters, a
  reference of every method of `LBMForce`, complete Python examples and troubleshooting.
  `devtools/check_user_guide.py` runs every example on the Reference platform and checks its output.
- The removal of the fluid momentum and the Mach number check are timed by the step count of the
  Context, which checkpoints restore: a run restarted from a checkpoint, with the fluid restored by
  `setFluidState()`, is identical to an uninterrupted run at any restart step
  (`testRestartFromCheckpoint`).

- Particle-fluid coupling on the Reference platform: explicit Euler-Maruyama drag and random force at
  the nearest node, the opposite force on the fluid (summed per node in particle order), only for the
  particles added to the force; coupled particles reaching a solid node while moving into the wall have
  their velocity reversed;
  forces computed once per step and reused by other force evaluations; a random generator owned by the
  force; warning for $`\text{friction}\times\Delta t > 1`$. Tests in `tests/TestLBMCoupling.h`. Documentation:
  `docs/theory.md` section 2, the user guide (two new examples, including a reporter of the full-step
  temperature).

- Force on the walls, `getWallForce()`: the momentum given to the solid nodes in the last step by
  bounce-back (momentum exchange method of Ladd) and by the coupled particles (reaction at solid nodes,
  reflections), divided by $`\Delta t`$. Tests: momentum of particles, fluid and walls conserved; in steady
  Poiseuille flow the force on the walls equals the body force on the fluid.

- Warning at Context creation on the CUDA, OpenCL and HIP platforms when particles are coupled, while the
  coupling was implemented only on the Reference platform (removed when the coupling was ported, below).

- Measured self-mobility as a function of $`\tau`$
  (`docs/theory.md`, section 2), and a warning for coupled particles when $`\tau > 1.7`$. Equipartition test.

- The populations are stored as deviations from the rest equilibrium, $`f_q - w_q`$, on all platforms, so
  that small hydrodynamic signals keep the full precision of the type. The fluid state of
  `getFluidState()`/`setFluidState()` is made of these deviations (a population is the value plus $`w_q`$);
  saving and restoring it remains exact. In double precision the rounding drift of the total momentum on a
  $`64^3`$ lattice drops from 3e-5 to 1e-8.

- Coupling schemes, `setCouplingScheme()`: `EulerMaruyama` (default) or `NVE`, friction only without random
  force. Saved by the serialization (version 3, which still reads versions 1 and 2).

- Fluid update on the CUDA, OpenCL and HIP platforms, with the arithmetic of the Reference platform:
  moments, removal of the fluid momentum (two-stage reduction without atomic operations), regularized
  collision with Guo forcing and push streaming, and the Mach number check. The fluid tests run on every
  platform and precision mode, with tolerances that follow the precision; in mixed and double precision
  the fluid agrees with the Reference platform to 1e-14 (`test_fluid_agrees_with_reference`).

- Solid nodes on the CUDA, OpenCL and HIP platforms: halfway bounce-back with one thread per solid node,
  and the force on the walls (`getWallForce()`) from the momentum exchange, with the static pressure of the
  weights computed once in double precision. The wall tests run on every platform; in mixed and double
  precision the fluid and the force on the walls agree with the Reference platform to 1e-14. On every
  platform the bounce-back now processes only the links from solid to fluid nodes, which leaves the fluid
  and the force on the walls unchanged and makes the populations stored at solid nodes independent of the
  order of the solid nodes.

- Particle-fluid coupling on the CUDA, OpenCL and HIP platforms, with the arithmetic of the Reference
  platform: drag and random force at the nearest node (random numbers from OpenMM's generator), the
  reactions summed per node in particle order without atomic operations (keys sorted with OpenMM's
  `ComputeSort`, one writer per node), reflection of the particles at walls and their contribution to
  `getWallForce()`, forces computed once per step and added at every force evaluation. The coupling tests
  run on every platform and precision mode; at $`T = 0`$ in double precision particles and fluid agree with the
  Reference platform to 2e-11 (`test_coupling_agrees_with_reference`). 61 us per step for 110 particles on
  a $`30^3`$ lattice on an NVIDIA A100. The warning of the GPU
  platforms is removed.
- On the GPU platforms the generator of OpenMM is consumed with one float4 per padded atom per step.
- `examples/`: kick of a bead with and without the fluid, thermalization of beads, a bead in a uniform
  flow (NVE), a fluid started from a shear wave with saving and loading of the state, and a plotting
  script (`examples/README.md`). A Python test runs each of them for a few steps.
- `examples/cocomo/`: the COCOMO2 model of proteins written from its article (`cocomo2.py`), the diffusion of
  SOD1 and of a disordered protein with and without the fluid (`diffusion.py`), kicks of a peptide and of ubiquitin (`kick.py`), and the diffusion
  coefficient of the centre of mass (`msd.py`).
- CMake reads the version of OpenMM from its library and stops with an error that names it below 8.3, or
  warns above 8.6, the newest tested version (before, only the presence of `ComputeSort.h` was checked).
- Checkpoints of the fluid and of the coupling: `LBMForce::createCheckpoint()` and `loadCheckpoint()` (bytes
  in Python) write what OpenMM checkpoints miss (populations, random numbers already drawn, wall force,
  the generator of the Reference platform), and `openmmlbm.saveCheckpoint()`, `loadCheckpoint()` and
  `LBMCheckpointReporter` keep them with an OpenMM checkpoint in one file. A restarted run is identical, bit
  for bit, to an uninterrupted one, also with the random force. `examples/cocomo/diffusion.py` has the
  options `--checkpoint` and `--restart`. New page of the user guide: `docs/user_guide/restart.md`.
- Between integration steps the coupling force is that of the next step, as OpenMM does for every force, instead of
  that of the last step. With `VerletIntegrator` the kinetic energy of a State, and so the temperature of
  `StateDataReporter`, is then that of the full step also for coupled particles (before, 363 K at 300 K for a free
  particle with $`\text{friction}\times\Delta t = 0.1`$). The random numbers of a step are drawn once and the
  trajectories are unchanged. Test `testFullStepKineticEnergy` on every platform.
- Approximate kinetic energy budget with the NVE scheme (kinetic energy plus viscous and drag dissipation, valid to
  $`O(\mathrm{Ma}^2, \mathrm{Kn}^2)`$), described in `docs/theory.md` and checked by
  `python/tests/TestEnergyBudget.py`.
- User guide: step-by-step installation of conda, OpenMM and the plugin for beginners
  (`docs/user_guide/installation.md`), and a tutorial that teaches OpenMM and the plugin through the
  examples (`docs/user_guide/tutorial.md`).

### Not yet implemented
- Thermal fluctuations of the fluid (fluctuating lattice Boltzmann): without them the diffusion coefficient
  of the coupled particles stays close to $`k_BT/(m\,\text{friction})`$ (user guide, limitations of the model).
- Time-centred drag.
- Open faces with imposed density or velocity (`docs/theory.md`, solid nodes).
- Tests of the HIP platform on AMD GPUs (it is built in continuous integration, not run).
