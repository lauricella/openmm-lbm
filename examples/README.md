# Examples

Complete scripts that use openmm-lbm from Python. Each one runs on its own, prints what it is doing and
explains its physics in the text at the top of the file (`python <script> --help` prints it).

If you are new to OpenMM, start from the [installation guide](../docs/user_guide/installation.md) and
the [tutorial](../docs/user_guide/tutorial.md), which goes through these examples in order.

| Script | What it shows | Default size | Time on an A100 GPU | Time on one CPU core (Reference) |
|---|---|---|---|---|
| [particle/kick.py](particle/kick.py) | a bead kicked in a fluid at rest, with and without the fluid | $`100^3`$ nodes, 2000 steps | 2 s | 10 min |
| [particle/thermal.py](particle/thermal.py) | a bead brought to temperature by the fluid; its temperature from the reporter of the plugin | $`10^3`$ nodes, 20000 steps | 6 s | 12 s |
| [particle/uniform_flow.py](particle/uniform_flow.py) | a bead dragged by a uniform flow; momentum and kinetic energy | $`20^3`$ nodes, 1000 steps | 1 s | 3 s |
| [fluid/initial_state.py](fluid/initial_state.py) | a fluid started from a shear wave; saving and loading the fluid state | 32 x 32 x 4 nodes, 1000 steps | 1 s | 2 s |
| [cocomo/diffusion.py](cocomo/diffusion.py) | diffusion of a protein (COCOMO2): the folded SOD1 (110 beads) or a disordered one, with and without the fluid | $`30^3`$ nodes, 2000 steps (`--preset smoke`) to 2e7 steps (200 ns) | 2 s (smoke), 30 min (200 ns) | 25 s (smoke) |
| [cocomo/kick.py](cocomo/kick.py) | a peptide, ubiquitin or SOD1 kicked in the fluid | $`100^3`$ nodes, 2000 steps | 10 s | 20 s with `--nodes 30` |
| [cocomo/shear.py](cocomo/shear.py) | SOD1 in a double Couette flow between two open faces moving in opposite directions: drift, rotation, profile of the fluid | 60 x 60 x 100 nodes, 1e6 steps (10 ns) | 11 min on an NVIDIA A30 | 20 s with `--box 10 10 --height 12 --steps 1000` |
| [cocomo/poiseuille.py](cocomo/poiseuille.py) | SOD1 in a Poiseuille flow, a channel between two walls driven by a uniform acceleration: drift, rotation, profile of the fluid | 60 x 60 x 100 nodes, 1e6 steps (10 ns) | - | 22 s with `--box 10 10 --height 12 --steps 1000` |
| [cocomo/msd.py](cocomo/msd.py) | mean square displacement and diffusion coefficient of the centre of mass | - | - | seconds |
| [plot.py](plot.py) | two columns of the text files of the examples, as a PNG image ([plot.py](#plotpy)) | - | - | seconds |
| [cocomo/surface.py](cocomo/surface.py) | solvent accessible surface of each residue of an all-atom structure, the input of the exposure scaling | - | - | 2 s (159 residues) |
| [opep/main.py](opep/main.py), model in [opep/opep8.py](opep/opep8.py) | a protein with the OPEP8 model (one particle per residue, folded domains and disordered regions) in the fluid, from an all-atom or a coarse-grained PDB file; also in a Couette or Poiseuille flow between walls (`--flow`) | $`40^3`$ nodes, 1000 steps | - | 28 s (SOD1, 110 particles) |

The times include the start of Python and OpenMM. The thermal example reads the velocities and writes the
temperature at every step, which costs more than the step itself on a GPU.

## Running an example

Activate the environment where OpenMM and openmm-lbm are installed, go to a working directory and run
the script with Python:

```bash
conda activate lbm
mkdir -p ~/lbm-runs && cd ~/lbm-runs
python /path/to/openmm-lbm/examples/particle/kick.py
```

The output files are written in the current directory. Options common to the simulation scripts (not
`cocomo/msd.py` and `plot.py`, which analyse their output):

- `--platform NAME`: `Reference`, `CUDA`, `OpenCL` or `HIP`. Without it the script takes CUDA, then
  OpenCL, then Reference, the first that is available.
- `--precision single|mixed|double`: precision on CUDA, OpenCL and HIP (default `mixed`).
- `--drag Explicit|Centered`: drag scheme of the coupling (default `Explicit`, `Centered` in `cocomo/shear.py` and
  `cocomo/poiseuille.py`; see
  [choosing the drag](../docs/user_guide/lattice.md#choosing-the-drag)); not in `fluid/initial_state.py`,
  which has no particles.
- `--viscosity NU`: kinematic viscosity in nm²/ps, in physical units. The plugin converts it to the relaxation time
  $`\tau = 3\nu\Delta t/\Delta x^2 + \tfrac12`$ of the lattice with the lattice spacing and the time step, and the
  script prints $`\tau`$ ([relaxation time](../docs/user_guide/lattice.md#relaxation-time)).
- `--dt DT`: time step in ps, of the integrator and of the lattice of the fluid, which advances once per step
  ([time step](../docs/user_guide/lattice.md#time-step)). Default 0.01 (10 fs, the step of the coarse-grained models)
  in `cocomo/kick.py`, `cocomo/shear.py`, `cocomo/poiseuille.py`, `opep/main.py`, `fluid/initial_state.py` and both
  presets of `particle/kick.py`; 0.001 in `particle/thermal.py` and `particle/uniform_flow.py`; in
  `cocomo/diffusion.py` that of the preset (0.01, and 0.002 for `rlp`). At a given viscosity the relaxation time
  changes with the time step, $`\tau = 3\nu\Delta t/\Delta x^2 + \tfrac12`$, and the script prints it; with the
  explicit drag $`\text{friction}\times\Delta t`$ must stay below 1, and with a fluctuating fluid $`k_BT`$ in lattice
  units grows as $`\Delta t^2`$ and must stay below the validated limit
  ([relaxation time](../docs/user_guide/lattice.md#relaxation-time)).
- `--spacing DX`: lattice spacing in nm, the side of the cubic cells of the fluid, in every simulation script.
  Default 0.5 in `cocomo/diffusion.py`, `cocomo/shear.py`, `cocomo/poiseuille.py`, `opep/main.py` and
  `fluid/initial_state.py`; 0.3 in `cocomo/kick.py`, `particle/thermal.py` and `particle/uniform_flow.py`; in
  `particle/kick.py` that of the preset (0.3, and 0.5 for `alanine`). With the fluid each side of the box must be a
  whole number of spacings ([rectangular boxes](#rectangular-boxes)).
- `--friction G`: friction of the coupling in 1/ps (`setFriction()`), and with `--no-lb` (`particle/kick.py`,
  `cocomo/diffusion.py`, `cocomo/kick.py`, `opep/main.py`) that of OpenMM's Langevin integrator. Default 10 in
  `particle/kick.py`, `particle/uniform_flow.py`, `cocomo/kick.py` and `opep/main.py`; 0.1 in `particle/thermal.py`;
  30 in `cocomo/shear.py` and `cocomo/poiseuille.py`; in `cocomo/diffusion.py` that of the preset (10 for `sod1`, 30
  for `sod1-g30`, 5 for `smoke`, 100 for `rlp`). See the
  [quick recipe](../docs/user_guide/lattice.md#quick-recipe) for its range.
- `--stencil NearestNode|Trilinear|ThreePoint|Keys`: interpolation stencil of the coupling (default `NearestNode`;
  see [interpolation stencils](../docs/user_guide/interpolation.md)), in the COCOMO2 and OPEP8 scripts
  (`cocomo/diffusion.py`, `cocomo/kick.py`, `cocomo/shear.py`, `cocomo/poiseuille.py`, `opep/main.py`). With a
  stencil other than `NearestNode` the default prefix of `cocomo/diffusion.py` ends with its name in lower case, for
  example `sod1_lb_on_centered_threepoint`.
- `--density RHO`: density of the fluid in kg/m³, in the same scripts (default 1000, 993 in `cocomo/kick.py`, 993.3
  in `opep/main.py`, water at 310 K). At the start these scripts print the lattice spacing, the time step,
  $`\tau`$, the density and the stencil that the plugin uses, in a line that starts with `Lattice:`.
- `--restrain I [I ...]`, `--restrain-file FILE`, `--restrain-k K`: in the same scripts, hold the particles `I`,
  numbered from 1 in the whole structure, near their starting positions (the structure centred in the box) with a
  harmonic restraint $`k d^2/2`$, where $`d`$ is the distance from the anchor in the periodic box (`periodicdistance`,
  so that a particle that crosses a face of the box is pulled back through it) and $`k`$ is `--restrain-k` in
  kJ/mol/nm² (default 1000: about 0.05 nm along each axis at 310 K). `--restrain-file` adds the numbers written in a
  file, separated by spaces or new lines (`#` starts a comment), for many particles, for example those that tie a
  protein or a condensate to a membrane. A number outside the structure or given twice is an error. The restrained
  particles stay coupled to the fluid
  ([Particles held in place](../docs/user_guide/api_reference.md#particles-held-in-place)), and the scripts print a
  line that starts with `Restraints:`. With `--restart` give the same options: the anchors come again from the
  structure and the box, and the restart stops if they have changed (`<prefix>_inputs.json`, see
  [the reference structure](#the-reference-structure-of-the-folded-domains), Restart). The functions are
  `restrained_particles()` and `restraint_force()` of `cocomo2.py` and `opep8.py`; in `opep/main.py` the restraints
  are in force group 4, apart from the energies of the model printed around the minimization.
- `--reference FILE`: in the same scripts, an all-atom structure of reference for the folded domains, for example the
  crystal structure of the protein: the elastic network takes its distances from it, mapped as the model of the run
  maps a structure, and in COCOMO2, unless `--surface` is given, the exposure scaling takes the surfaces of its atoms,
  while the starting positions still come from the structure. The scripts check that it holds the residues of the
  structure one by one and print a line that starts with `Reference`. See
  [the reference structure of the folded domains](#the-reference-structure-of-the-folded-domains).
- `--temperature T`: temperature in K. Every simulation script has it, also those that run without noise by
  default. At $`T = 0`$ there is nothing stochastic, no random force on the particles and no thermal fluctuations of
  the fluid, but the drag stays: particles and fluid exchange momentum without a thermostat (the same as the coupling
  scheme `NVE`). The default is 0 in the kick and uniform-flow examples and in `fluid/initial_state.py`, 300 K in
  `particle/thermal.py`, 298 K in `cocomo/diffusion.py`, `cocomo/shear.py` and `cocomo/poiseuille.py`, and 310 K in
  `opep/main.py`.
- `--steps N`: number of steps.
- `--report N`: steps between reports, in `cocomo/diffusion.py` (the lines of the log and of the text files and the
  frames of the trajectory; default that of the preset), `cocomo/shear.py` and `cocomo/poiseuille.py` (default
  1000) and `opep/main.py` (default 100). `--interval N` is the same for the printed table of
  `particle/uniform_flow.py` (default 50) and `fluid/initial_state.py` (default 100).

The options of a single example are described with it below; `--help` lists all of them with their defaults.

## The examples

### particle/kick.py

A bead starts with velocity $`v_0`$ along $`x`$ in a fluid at rest, at zero temperature (`--temperature 0`, the
default: drag only, no random force).

- With the fluid, the drag passes the momentum of the bead to the fluid at its node, and the fluid
  moves along with the bead. The velocity decays more slowly than an exponential and the bead travels
  further than $`v_0/\gamma`$: with the default parameters, 0.958 nm instead of 0.900 nm.
- With `--no-lb` the same bead is integrated by OpenMM's `LangevinMiddleIntegrator` at the same friction and
  temperature: at zero temperature $`v(t) = v_0\exp(-\gamma t)`$, with no hydrodynamics.
- With `--temperature 300` the bead also receives the random force of the coupling: its velocity decays to thermal
  fluctuations around zero.
- `--preset alanine` uses a bead with the mass of an alanine residue in a lattice of 0.5 nm.
- `--velocity` sets $`v_0`$ along $`x`$ in nm/ps (9 with the default preset, 15 with `alanine`), and `--mass` the mass
  of the bead in Da (71.079 with `alanine`; the default bead has the mass of 5 lattice cells of fluid,
  $`5\rho\Delta x^3`$). `--nodes`, `--spacing`, `--dt`, `--friction`, `--viscosity`, `--density` and `--steps`
  replace those of the preset.

The output file `kick_bead_lb_on.txt` (or `_lb_off`) has one line per step: time, velocity (vx, vy, vz,
|v|) and position. Plot the speed against time on a logarithmic scale to see the difference between
the two cases.

### particle/thermal.py

One bead, started with the velocity $`\sqrt{k_BT/m}`$ along $`x`$, in a box of 3 nm with $`10^3`$ nodes; the
friction and the random force of `LBMForce` (the Euler-Maruyama scheme) bring it to 300 K. The temperature of the
beads is written at every step in `thermal_temperature.txt` by the reporter of the plugin,
`openmmlbm.LBMTemperatureReporter`, which gives the right temperature for the drag scheme
([theory.md](../docs/theory.md), section 2), and the script prints its mean at the end. With `--beads N` (or `--particles N`) there are N beads at random positions.

- The default friction is small, 0.1/ps, so one bead needs about 10 ps to thermalize and its
  temperature fluctuates strongly. Use `--steps 200000` or more beads for a stable mean.
- `--cells N` gives the mass of the bead in lattice cells of fluid, $`N\rho\Delta x^3`$ (default 5), and
  `--velocity` its initial velocity along $`x`$ in nm/ps (default $`\sqrt{k_BT/m}`$).
- `--removal N` removes the momentum of the fluid every N steps (default 0, never).
- `--seed S` fixes the random numbers: with the same seed, a run on the same platform is repeated
  exactly.

### particle/uniform_flow.py

The fluid starts with a uniform velocity of 0.09 nm/ps and a bead of one lattice cell at rest, at zero temperature (no
random force). The table printed every 50 steps shows the bead reaching the velocity of the fluid, the total momentum of
bead and fluid (conserved to rounding, below 1e-13), and the kinetic energies. The total kinetic energy decreases: the
drag and the viscosity dissipate it (see [docs/theory.md](../docs/theory.md), section 2). `--flow U` sets the initial
velocity of the fluid along $`x`$ in nm/ps (default 0.09), `--cells N` the mass of the bead in lattice cells of fluid
(default 1), `--friction` its friction (default 10/ps) and `--interval N` the steps between lines of the table
(default 50).

### fluid/initial_state.py

The fluid starts from a shear wave, $`u_x = U\sin(2\pi y/L)`$, built with `setFluidState()` from the D3Q19
equilibrium; the script prints its amplitude next to the decay $`U\exp(-\nu k^2 t)`$ of a Newtonian fluid, every
`--interval` steps (default 100). `--amplitude U` sets $`U`$ in nm/ps (default 0.05), and `--spacing` the lattice
spacing (default 0.5 nm).
`--save state.npz` writes the fluid state and the time at the end, and `--load state.npz` starts a new run from
them: two runs of 500 steps give exactly the run of 1000 steps. The function `equilibrium_deviation()` can be reused
to start the fluid from any density and velocity field. With `--temperature 298` the fluid has thermal fluctuations:
the amplitude of the wave then fluctuates around the same decay, by 0.002 to 0.004 nm/ps with the default grid
(the mean of eight runs follows $`U\exp(-\nu k^2 t)`$ within its error), and a run continued with `--load` draws new
random numbers.

### fluid/flow.py

The walls and the imposed flows of `cocomo/shear.py`, `cocomo/poiseuille.py` and `opep/main.py` (`--flow`), in one
module that the scripts import: they add `fluid/` to the Python path, so keep `flow.py` there, next to
`initial_state.py`, whose `equilibrium_deviation()` it uses. The flows are along $`x`$ and sheared along $`z`$;
$`x`$ and $`y`$ stay periodic.

- **Couette flow between two open faces.** `set_couette_faces(force, velocity)` makes `ZMin` and `ZMax` of an
  `LBMForce` `DensityVelocity` faces at the density of the fluid (set it first), moving with $`-v`$ and $`+v`$ along
  $`x`$, and turns off the removal of the momentum of the fluid, as open faces require.
  `couette_profile(velocity, nodes_z, spacing)` returns the steady profile
  $`u_x(z) = -v + 2v(z + \Delta x)/((n_z + 1)\Delta x)`$, $`\mp v`$ one node beyond the faces;
  `couette_shear_rate(velocity, nodes_z, spacing)` is its slope, `rest_plane(nodes_z, spacing)` the height
  $`(n_z - 1)\Delta x/2`$ where it is zero, and `couette_faces(nodes_z, spacing)` the planes $`-\Delta x/2`$ and
  $`(n_z - 1/2)\Delta x`$ that bound the particles.
- **Poiseuille channel.** `set_poiseuille_channel(force, acceleration, nodes)` makes the plane of nodes $`k = 0`$
  solid (bounce-back walls) and sets the body acceleration $`g`$ along $`x`$, keeping the momentum that it gives to
  the fluid. `channel_walls(nodes_z, spacing)` gives the wall planes $`\Delta x/2`$ and $`(n_z - 1/2)\Delta x`$,
  `poiseuille_acceleration(viscosity, velocity, width)` the acceleration $`g = 8\nu v/H^2`$ of a speed $`v`$ on the
  centre line of a channel $`H`$ wide, and `poiseuille_profile(acceleration, viscosity, nodes_z, spacing, tau)` the
  steady profile of the scheme with the slip of the walls ([cocomo/poiseuille.py](#cocomopoiseuillepy)), with
  $`\tau`$ from `getLatticeParametersInContext()`.
- **The starting fluid.** `set_fluid_profile(force, context, flow, nodes, spacing, dt, solid_plane=False)` starts the
  fluid with the velocity $`u_x`$ = `flow(z)` on every plane of nodes (`setFluidState()`, the equilibrium
  populations); with `solid_plane=True` the solid plane of the channel holds no fluid.
- **Walls.** `wall_potential(kind, epsilon, sigma, lower, upper, height)` is the repulsive potential `wca` or `hertz`
  of the planes `lower` and `upper` on the particles, an OpenMM `CustomExternalForce` (formulas in
  [cocomo/shear.py](#cocomoshearpy), Wall potential); `check_wall_arguments(parser, args)` gives the default strength
  of `--wall-epsilon` (2.5 kJ/mol for `wca`, 125 for `hertz`) and stops a script whose strength or range is not
  positive.
- **Speed.** `sound_speed(spacing, dt)` is the speed of sound of the lattice, $`c_s = \Delta x/(\sqrt{3}\,\Delta t)`$,
  and `check_mach(parser, velocity, spacing, dt, what)` stops a script whose flow is faster than `MACH_LIMIT` times
  $`c_s`$ (0.1).
- **Reporters.** `ProfileReporter(file, interval, force, nodes, append=False)` writes the time and the mean velocity
  $`u_x`$ of the fluid on each plane of nodes along $`z`$; `FlowTemperatureReporter(file, interval, force, flow,
  height, append=False)` writes the step, the time and the temperature of the coupled particles from their
  velocities relative to `flow` at their height, with the velocity that has the right temperature for the drag scheme
  (as `openmmlbm.LBMTemperatureReporter`).

### cocomo/diffusion.py and cocomo/msd.py

A coarse-grained protein diffuses in a box of fluid. The model is COCOMO2
([cocomo/cocomo2.py](cocomo/cocomo2.py), see below). Every bead is coupled to the fluid, which is also
the thermostat; with `--no-lb` the beads are integrated by OpenMM's Langevin integrator at the same
friction, without hydrodynamics.

```bash
export EX=/path/to/openmm-lbm/examples                   # the folder of the examples
python $EX/cocomo/diffusion.py --preset smoke            # SOD1, 2000 steps: a quick check
python $EX/cocomo/diffusion.py --preset sod1 --seed 1    # SOD1, 200 ns, about 30 minutes on an A100
python $EX/cocomo/msd.py sod1_lb_on_com.txt              # diffusion coefficient of the protein
python $EX/cocomo/diffusion.py --preset sod1-g30 --drag Centered --fluid-fluctuations --seed 1
                                                         # fluctuating fluid, 50 ns, about 20 minutes on an A100
# with --drag Centered the prefix of the files is sod1_lb_on_centered
# with a fluctuating fluid use the centred drag: --drag Centered --fluid-fluctuations (prefix sod1_lb_on_centered_fluct)
# for water instead of five times its viscosity add --viscosity 0.893 (298 K) or --viscosity 0.696 --temperature 310
# --vtk 10000 writes the fluid and the beads every 10000 steps for ParaView: open sod1_lb_on.pvd
```

- `--preset sod1` runs the folded protein SOD1 (box 15 nm, friction
  10/ps, 298 K, $`\Delta t`$ 10 fs, $`\nu = 5.0175`$ nm²/ps, five times the viscosity of water at 20 °C, removal of the
  fluid momentum at every step);
  `--preset sod1-g30` a larger box (30 nm) with friction 30/ps for 50 ns.
- `--preset rlp` is an intrinsically disordered protein of 166 residues, without elastic network (box 20 nm,
  friction 100/ps, $`\Delta t`$ 2 fs, $`\nu = 1.0035`$ nm²/ps, water at 20 °C, 10 ns). Its full-step temperature
  stays at about 260 K, 13% below 298 K: with this large friction the fluid, which has no thermal fluctuations of its
  own without `--fluid-fluctuations`, takes a large part of the momentum of the beads (docs/validation.md, T2 and T6).
- The script writes the trajectory (DCD, positions in Å as in every DCD file, wrapped into the box), the energies
  (OpenMM's log), the temperature of the beads and the centre of mass of the protein (`<prefix>_com.txt`, in nm, not
  wrapped into the box), which `msd.py` reads. `msd.py --finite-size` also gives the diffusion coefficients
  corrected for the size of the periodic box, cubic or rectangular, from the hydrodynamic interactions with the
  periodic images ([finite_size.md](../docs/user_guide/finite_size.md)); the measured values are printed first.
- **`msd.py`** averages the mean square displacement over all time origins, for lag times up to `--max-lag` times the
  length of the run (default 0.1), writes it to `<input>.msd` (lag time in ps, total, x, y, z in nm²) and fits
  $`\mathrm{MSD} = 6Dt + c`$, and each component $`2D_\alpha t + c`$, between the fractions `--fit FROM TO` of the
  largest lag time (default 0.1 0.9). It prints the lag times of the fit with the coefficients.
- **Temperature.** `<prefix>_temperature.txt` (step, time in ps, temperature in K) is written by the reporter of the
  plugin, `openmmlbm.LBMTemperatureReporter`, which gives the right temperature for the drag scheme
  ([theory.md](../docs/theory.md), section 2, Which velocity has the right temperature); with `--no-lb` by OpenMM. The
  end of the run prints its mean. With `--fluid-fluctuations` the script also writes
  `<prefix>_fluid_temperature.txt`, the temperature of the fluid every 10 reports, from the velocities of the nodes:
  the fluid of a cell, of mass $`m_c = \rho\Delta x^3`$, has $`k_BT/2`$ per component of its momentum
  ([theory.md](../docs/theory.md), section 7). With the preset `sod1-g30` (friction 30/ps), the centred drag and the
  fluctuating fluid keep the beads and the fluid at the set temperature, at 298 K and with `--temperature 310`;
  without fluctuations the fluid is cold and the beads are 16% below $`T`$ with the centred drag, 0.7% with the
  explicit one; the explicit drag with a fluctuating fluid makes them 20% too hot (numbers in
  [validation.md](../docs/validation.md#temperature-of-sod1-with-a-fluctuating-fluid-examplescocomodiffusionpy-cuda-nvidia-a100)).
- **Viscosity.** The presets `sod1` and `sod1-g30` use five times the viscosity of water. For a protein in water pass the viscosity of water at the temperature of the run, in nm²/ps:
  `--viscosity 0.893` at 298 K, `--viscosity 0.696 --temperature 310` at 310 K; the plugin converts it to the
  relaxation time. With the preset `sod1-g30`, the centred drag and the fluctuating fluid the temperatures are right
  at this viscosity as well, and the protein diffuses 3 to 6 times faster: 11 to 22 Å²/ns instead of 3 to 4 Å²/ns
  (runs of 20 ns, numbers in
  [validation.md](../docs/validation.md#temperature-of-sod1-with-a-fluctuating-fluid-examplescocomodiffusionpy-cuda-nvidia-a100)).
- **Long runs.** Every `--checkpoint` steps (default: every 100 reports) the script saves the whole run,
  fluid included, in `<prefix>.chk`. If the run stops, for example at the time limit of a job, the same
  command with `--restart` continues it from the last checkpoint up to `--steps`, exactly as an
  uninterrupted run: the text files and the collection of VTK files, `<prefix>.pvd`, are cut at the checkpoint and
  continued, and the trajectory continues in `<prefix>_<step>.dcd`. See
  [saving and continuing a simulation](../docs/user_guide/restart.md). The restart stops if the input files, the
  System or the integrator differ from those that the run recorded at its start in
  `<prefix>_inputs.json` (the same in `shear.py`, `poiseuille.py` and `opep/main.py`; see
  [the reference structure](#the-reference-structure-of-the-folded-domains), Restart).
- `--domain FIRST LAST` chooses the folded domain (residues counted from 1, both included): the residues whose
  nonbonded terms are scaled by their solvent exposure and, unless `--enm-domain` is also given, the residues
  joined by the elastic network. The defaults of every preset and the rules of these options, the same in the four
  COCOMO2 scripts, are in [folded domains in the scripts](#folded-domains-in-the-scripts).
- `--pdb` and `--surface` run another structure with the parameters of the preset (its structure, surface and
  domains are then not used; a structure without domain options is a disordered protein), also one with several
  proteins, each with its own folded domains (`--domains FILE`): see
  [several proteins in one structure](#several-proteins-in-one-structure). `--all-atom FILE` instead of `--pdb`
  reads an all-atom structure, with a bead at the alpha carbon of every residue (see
  [the structure files](#the-structure-files-all-atom-and-one-bead-per-residue)). `--reference FILE` takes the elastic
  network of the folded domains, and their surfaces unless `--surface` is given, from an all-atom structure of
  reference ([the reference structure](#the-reference-structure-of-the-folded-domains)).

### cocomo/kick.py

The kick experiment of [particle/kick.py](particle/kick.py) with a protein: every bead starts at
9 nm/ps along x (`--velocity`), at zero temperature by default. `--preset peptide` kicks the flexible peptide
GRGDSPYS (8 beads), `--preset ubiquitin` ubiquitin (76 beads) held folded by an elastic network over the whole
chain, `--preset sod1` the SOD1 of `diffusion.py`, with the same structure, exposure and elastic network (`--domain`
and `--enm-domain` work as in `diffusion.py`). The output has the velocity and position of the centre of mass and
the radius of gyration at every step. With the default box (30 nm, $`100^3`$ nodes) a run takes about 10 seconds on
a GPU; on the Reference platform use a smaller box, for example `--box 9` or `--nodes 30` (20 seconds). The momentum
of the fluid is never removed, so the protein ends at the velocity of the whole system, $`M v_0/(M + M_\text{fluid})`$.

- **At a temperature.** With `--temperature T` the beads receive the random force, and with `--fluid-fluctuations`
  (and `--drag Centered`) the fluid fluctuates too. `--equilibration N` runs N steps at T, from velocities drawn at
  T, before the kick adds $`v_0`$ along x to every bead. A single kick is then lost in the thermal velocity of the
  centre of mass, $`\sqrt{k_BT/M}`$ (about 0.015 nm/ps for SOD1 at 300 K), after about a picosecond: `--repeats N`
  runs N independent kicks (seeds `--seed`, `--seed` + 1, ...) and writes their mean, with the standard error of vx in a
  last column. To follow the decay down to a velocity $`V`$ about $`(\sqrt{k_BT/M}/V)^2`$ kicks are needed. In
  linear response the mean decay is the one at zero temperature.

  ```bash
  python $EX/cocomo/kick.py --preset sod1 --temperature 300 --fluid-fluctuations --drag Centered \
      --equilibration 5000 --repeats 100 --output kick_sod1_300K.txt
  ```

The centre of mass is weighted by the masses, and the elastic network of ubiquitin covers the whole chain. The
exposure threshold is the lambda = 0.7 of COCOMO2 (`--lam`).

### cocomo/shear.py

SOD1 in a flow out of equilibrium, a double Couette flow. The box is open along $`z`$, between two `DensityVelocity`
faces at the density of the fluid that move along $`x`$ in opposite directions, $`-v`$ at `ZMin` and $`+v`$ at `ZMax`
([open faces](../docs/user_guide/api_reference.md#open-faces)), and periodic along $`x`$ and $`y`$. The faces hold
their velocity one node beyond the box, so the shear rate is $`\dot\gamma = 2v/((n_z + 1)\Delta x)`$ and the flow is
at rest at $`z_0 = (n_z - 1)\Delta x/2`$, half a spacing below the middle of the box, where the protein starts.
Nothing holds the protein, neither a restraint nor a wall: it turns about $`y`$ with the vorticity of the flow and is
carried along $`x`$ when it diffuses away from $`z_0`$. The protein is the SOD1 of `diffusion.py`, with the same
structure, exposure and elastic network (`--domain` and `--enm-domain` work as there). The fluid starts with the
linear profile of the faces (`setFluidState()`, as in `fluid/initial_state.py`). The defaults are those of a protein
in water: 298 K, $`\nu`$ = 0.893 nm²/ps, friction 30/ps, centred drag and fluctuating fluid, a box of
30 x 30 x 50 nm (`--box 30 30 --height 50`), $`v`$ = 0.5 nm/ps ($`\dot\gamma`$ = 0.0198/ps) and 10 ns, which take
11 minutes on an NVIDIA A30 (1370 ns/day; 2400 ns/day without fluctuations of the fluid).

```bash
python $EX/cocomo/shear.py --velocity 0.5 --steps 1000000 --output shear
```

- **Speed of the faces.** The faces must move well below the speed of sound of the lattice,
  $`c_s = \Delta x/(\sqrt3\,\Delta t)`$, 28.9 nm/ps with $`\Delta x`$ = 0.5 nm and $`\Delta t`$ = 0.01 ps. The script
  refuses faces faster than Mach 0.1, 2.9 nm/ps. Keep them at 1 nm/ps or below (Mach 0.035): the fluctuating fluid
  adds to the flow a thermal velocity of standard deviation $`\sqrt{k_BT/(\rho\Delta x^3)}`$ per node and component,
  0.18 nm/ps at 298 K, and its largest values on the lattice reach about five times that. Faces moving at 1 nm/ps
  keep the fluid at the temperature of the run on every plane, the planes of the faces included
  ([validation.md](../docs/validation.md#fluctuating-fluid-teststestlbmfluctuationsh-all-platforms)).
- **Shear rate.** The shear rates within reach are those of molecular dynamics: $`v`$ = 0.5 nm/ps over 50 nm gives
  $`\dot\gamma = 2\cdot10^{10}`$ /s. With a rotation time of SOD1 in water of about 7 ns (Stokes-Einstein-Debye with
  a hydrodynamic radius of 2 nm) the Weissenberg number $`\dot\gamma\tau_r`$ is about 140, and about 30 at
  $`v`$ = 0.1 nm/ps. A Weissenberg number of 1 needs $`v`$ of about 0.004 nm/ps with this height, far below the
  thermal velocity of the fluid: the flow then shows only in averages over long runs.
- **Fluctuations of the fluid.** By default the fluid fluctuates at `--temperature`, with the centred drag, and is the
  thermostat of the beads. `--no-fluid-fluctuations` gives a fluid without thermal fluctuations, faster (2400 instead
  of 1370 ns/day with the defaults). The beads still receive the random force of the coupling, but the fluid has no
  temperature of its own and cools them: in `diffusion.py`, with the centred drag and the same friction, SOD1 stays
  16% below the set temperature (see [diffusion.py](#cocomodiffusionpy-and-cocomomsdpy), Temperature).
- **Height and sides.** `--height` keeps the protein away from the faces: in water it diffuses by about 5 nm along
  $`z`$ in 100 ns. A bead that crossed a face would be coupled to the fluid next to the opposite face, which moves the
  other way: the coupling wraps the positions into the periodic box of OpenMM, and the faces are not a Lees-Edwards
  boundary. `--box LX LY` gives the sides along $`x`$ and $`y`$: the protein interacts through the fluid with its
  periodic images at that distance.
- **Wall potential.** The faces neither reflect the beads nor push them back. `--wall-potential wca` or `hertz` adds a
  repulsive potential of the two faces on every bead, an OpenMM `CustomExternalForce` (`wall_potential()` of
  [fluid/flow.py](#fluidflowpy)), with $`d`$ the distance of the bead from the face, $`z + \Delta x/2`$ from `ZMin` and
  $`(n_z - 1/2)\Delta x - z`$ from `ZMax`:
  - `wca`: $`U(d) = 4\varepsilon[(\sigma/d)^{12} - (\sigma/d)^6] + \varepsilon`$ for $`d < 2^{1/6}\sigma`$, zero beyond:
    impenetrable;
  - `hertz`: $`U(d) = \varepsilon\,\max(0, 1 - d/\sigma)^{5/2}`$: soft, at most $`\varepsilon`$ at the face, so a
    bead pushed hard can still cross it.

  `--wall-epsilon` gives $`\varepsilon`$ in kJ/mol (default 2.5 for `wca`, about $`k_BT`$ at 300 K, and 125 for
  `hertz`, about $`50\,k_BT`$) and `--wall-sigma` gives $`\sigma`$ in nm (default 0.5, one lattice spacing). The
  force is along $`z`$ only: along the faces the protein slides freely, and only the fluid drags it. The default,
  `none`, gives the runs without the potential. A run continued with `--restart` needs the same options.
- **Output.** `<prefix>_motion.txt` has, every `--report` steps, the centre of mass (not wrapped into the box), the
  velocity of the imposed flow at its height, the rotation of the protein from its starting structure as a
  quaternion (best fit weighted by the masses) and the angle of rotation about $`y`$ accumulated since the start.
  `<prefix>_profile.txt` has the mean velocity $`u_x`$ of the fluid on each plane of nodes, every `--profile`
  steps (default 10000, 100 ps). The trajectory, the temperature of the beads, the checkpoints and `--restart` work as in `diffusion.py`;
  the accumulated angle is written with all its digits, so that a restarted run continues it exactly.
- **ParaView.** `--vtk N` writes every N steps the fluid, density and velocity on the nodes, and the beads, with
  their positions, velocities and masses, in VTK files in OpenMM units (`openmmlbm.LBMVTKReporter`, as in
  `diffusion.py`): open `<prefix>.pvd` in ParaView for the whole series. The velocity of the fluid is the whole
  velocity, the Couette flow plus the thermal fluctuations, which in a single snapshot are of the same size as the
  flow (0.18 nm/ps per node against 0.5 nm/ps at the faces): the profile shows in averages over planes or over
  time. With the default box the files of the fluid of one snapshot take about 6 MB, so `--vtk 10000` (every
  100 ps) writes about 0.6 GB in 10 ns. A restarted run rewrites the files after the checkpoint and keeps the
  series in order.
- **Rotation.** A sphere turns at $`\dot\gamma/2`$. A body of another shape turns faster or slower as its
  orientation changes (the Jeffery orbits of an ellipsoid), and its mean rate differs from $`\dot\gamma/2`$. In a
  run of 10 ns with the defaults (NVIDIA A30, mixed precision) SOD1 turned about $`y`$ at
  $`0.81 \pm 0.02\,\dot\gamma/2`$ (blocks of 1 ns between 0.73 and 0.89); over windows of 100 ps its rate went from
  0.35 to 1.3 $`\dot\gamma/2`$ and back twice per turn, as for an elongated body. Runs of 1 ns with a fluid
  without fluctuations and the explicit drag, at zero temperature and at 298 K, gave 0.74, within the spread of the
  blocks: the changes of
  the rate come from the shape, not from the noise. The beads were at 299.5 K: the temperature of
  `<prefix>_temperature.txt` includes the velocity of the flow at the beads.

### cocomo/poiseuille.py

SOD1 in a Poiseuille flow, the companion of `shear.py`: a channel between two walls, driven along $`x`$ by a
uniform acceleration $`g`$ of the fluid (`setBodyAcceleration()`), the force of a pressure gradient $`\rho g`$. The
plane of nodes $`k = 0`$ is solid, with bounce-back walls, and the lattice is periodic, so the plane bounds the channel
on both sides: the walls lie halfway between the solid plane and the first fluid planes, at $`z = \Delta x/2`$ and
$`z = (n_z - 1/2)\Delta x`$, the channel is $`H = (n_z - 1)\Delta x`$ wide and its centre line is the middle of the
box. The steady profile is the parabola
$`u_x(z) = g/(2\nu)\,(z - \Delta x/2)\,((n_z - 1/2)\Delta x - z)`$ plus the uniform slip of the bounce-back walls,
$`g\Delta x^2(16\Lambda - 3)/(24\nu)`$ with $`\Lambda = (\tau - 1/2)/2`$, the exact solution of the scheme
([theory.md](../docs/theory.md#solid-nodes-and-walls)), $`-7\cdot10^{-5}`$ of the centre-line speed with the
defaults. The script takes the speed at the centre line (`--velocity`, default 0.5 nm/ps) and computes
$`g = 8\nu v/H^2`$; the fluid starts with the steady profile and the beads with the flow at their height. The
protein starts on the centre line, or `--position` nm away from it (negative below), and nothing holds it.

```bash
python $EX/cocomo/poiseuille.py                       # SOD1 on the centre line, v = 0.5 nm/ps, 10 ns
python $EX/cocomo/poiseuille.py --position -10        # 10 nm below the centre line
```

- **What to expect.** On the centre line the shear rate is zero: the protein is carried along $`x`$ at about the
  centre-line speed and does not turn on average. The curvature of the profile makes it lag slightly behind the fluid
  at its centre of mass ($`a^2 g/(6\nu)`$ for a sphere of radius $`a`$, Faxen's law). Away from the centre line it
  turns about $`y`$ with the local vorticity, at about half the local shear rate, $`(g/2\nu)(z_c - z)`$, in opposite
  directions on the two sides of the centre line. The end of the run prints the mean velocity of the centre of mass
  along $`x`$ and the mean flow at its height, and the mean rate of rotation.
- **Speed.** As in `shear.py`: the script refuses a centre line faster than Mach 0.1 (2.9 nm/ps), and 1 nm/ps or
  less (Mach 0.035) is recommended. With $`v`$ = 0.5 nm/ps in a channel of 49.5 nm, $`g = 1.5\cdot10^{-3}`$ nm/ps²
  (a pressure gradient of $`1.5\cdot10^{15}`$ Pa/m), the shear rate is 0.04/ps at the walls and 0.004/ps at 2.5 nm
  from the centre line, and the Reynolds number of the channel, $`vH/\nu`$, is 28.
- **Walls.** A coupled bead whose nearest node is solid and that moves into the wall has its velocity reversed
  ([coupled particles](../docs/user_guide/api_reference.md#coupled-particles), Walls): unlike the open faces of
  `shear.py`, nothing crosses the walls. Bounce-back walls keep the fluctuating fluid at equilibrium up to the wall.
  The script refuses a `--position` that puts a bead within one spacing of a wall. `--wall-potential wca` or `hertz`,
  with `--wall-epsilon` and `--wall-sigma`, adds the repulsive potential of `shear.py` on the wall planes
  $`z = \Delta x/2`$ and $`(n_z - 1/2)\Delta x`$, which keeps the beads off the walls before they reach the solid
  nodes; the reflection stays.
- **Temperature.** `<prefix>_temperature.txt` has the temperature of the beads from their velocities relative to the
  imposed flow at the height of each bead: the translation with the flow, 0.5 nm/ps on the centre line, would add
  about 1000 K to the temperature of `openmmlbm.LBMTemperatureReporter`. As in `shear.py` the fluid fluctuates by
  default, and `--no-fluid-fluctuations` turns its fluctuations off (`shear.py`, Fluctuations of the fluid).
- **Output.** The other files are those of `shear.py`: motion (centre of mass, flow at its height, rotation),
  profile of the fluid every `--profile` steps (the solid plane has zero velocity), trajectory, checkpoints with
  `--restart`, and `--vtk N` for ParaView. `poiseuille.py` takes the motion reporter from `shear.py`, which must stay
  next to it, and the walls, the flow and the other reporters from [fluid/flow.py](#fluidflowpy).

### Several proteins in one structure

`cocomo/diffusion.py`, `cocomo/kick.py`, `cocomo/shear.py` and `cocomo/poiseuille.py` run any coarse-grained
structure (`--pdb`) or all-atom structure (`--all-atom`), also one with several proteins, or several copies of one,
each folded protein held by its own elastic network.

- **The PDB file.** One bead per residue, as `cocomo2.read_beads()` reads it: the residue name in columns 18-20 and
  the position in Å in columns 31-54. The chain of a bead is its segment identifier (columns 73-76) or, without it,
  its chain identifier (column 22). Consecutive beads with the same identifier form one chain, and bonds and angles
  join them. **Give every protein its own identifier**: two proteins that follow each other with the same identifier
  are one chain, bonded at the junction. The chains are numbered 1, 2, ... in the order of the file.
- **The folded domains of every chain** are given by `--domains FILE`, a text file with one line per chain, in the
  order of the chains:

  ```text
  # one line per chain, in the order of the PDB file
  1 108            # chain 1: one folded domain, residues 1 to 108 of the chain
  10 60, 70 150    # chain 2: two folded domains
  -                # chain 3: no folded domain (a disordered protein)
  ```

  - On each line, pairs `FIRST LAST` separated by commas: residue numbers counted from 1 inside the chain (the
    position of the bead in its chain, not the residue number written in the PDB file), both included, in increasing
    order and without overlaps.
  - `-` alone: a chain without folded domain.
  - `#` starts a comment; empty lines are skipped.
  - The file must have exactly one line per chain. The script stops with an error that names the file, the line and
    the chain for a wrong number of lines, a domain outside its chain, overlapping domains or a malformed pair.

  The script converts the domains to the numbering of the whole structure (`cocomo2.read_domains()`) and prints them
  at the start of the run. For chains of 100, 150 and 200 beads, the lines `10 12, 20 23`, `2 10` and
  `1 5, 13 34, 38 42` become the domains 10-12, 20-23, 102-110, 251-255, 263-284 and 288-292 of the structure.
- **What a domain does.** In a folded domain the nonbonded terms are scaled by the solvent exposure of each residue,
  and the elastic network joins the beads at least three residues apart and closer than 0.9 nm in the starting
  structure, or in the reference structure of `--reference` ([cocomo2.py](#cocomococomo2py)). The network joins only
  beads of the same domain: each folded structure is held on its own, and two chains are never joined, nor two
  domains of one chain (give one range to hold a whole chain). Springs between proteins, to hold a complex together,
  are not part of the model here: they would be an extra force of the System, for example a `HarmonicBondForce`
  between chosen beads.
- **Elastic network and exposure apart.** `--enm-domains FILE`, in the same format, gives the domains of the elastic
  network when they differ from those of the exposure (as the SOD1 presets, 1-108 and 2-109). Without it,
  `--domains` sets both. `--domain FIRST LAST` and `--enm-domain FIRST LAST` remain for one range in the numbering
  of the whole structure; ranges and files cannot be mixed.
- **Surfaces.** `--surface` takes one file with the surface of every residue of the structure, or one file per chain
  in the order of the chains, with `-` in place of the file of a chain without folded domain. Each file has one value
  per residue, in nm² (`surface.py` writes it from the all-atom structure of the protein). A folded domain on a chain
  given `-` is an error. With `--reference` and without `--surface` the surfaces come from the atoms of the reference,
  chain by chain ([the reference structure](#the-reference-structure-of-the-folded-domains)).
- **Output by chain.** With more than one chain, `diffusion.py` also writes `<prefix>_com_<k>.txt`, the centre of
  mass of chain $`k`$, which `msd.py` reads like `<prefix>_com.txt`; `shear.py` and `poiseuille.py` write
  `<prefix>_motion_<k>.txt`, the motion and rotation of chain $`k`$, instead of `<prefix>_motion.txt`. `kick.py`
  kicks every bead and writes the motion of all the beads together. The structure is centred as a whole: in the box
  (`diffusion.py`, `kick.py`), on the plane where the flow is at rest (`shear.py`) or on the centre line, moved by
  `--position` (`poiseuille.py`).
- **Box.** Make the box large enough for all the proteins, with the distances that the structure gives them: the
  scripts do not move the proteins apart (the energy minimization at the start removes small clashes).

For example, two copies of SOD1, the second with two domains, and a disordered peptide in one structure:

```bash
cat > three.domains <<'END'
1 108
2 50, 60 109
-
END
python $EX/cocomo/diffusion.py --preset sod1-g30 --pdb three.pdb --surface sod1.surface sod1.surface - \
    --domains three.domains --output three
python $EX/cocomo/msd.py three_com_1.txt
python $EX/cocomo/shear.py --pdb three.pdb --surface $EX/cocomo/data/sod1.surface $EX/cocomo/data/sod1.surface - \
    --domains three.domains --height 60 --wall-potential wca
```

`diffusion.py` looks for a `--pdb`, `--all-atom`, `--surface` or `--reference` file that is not in the working
directory in `cocomo/data/`; the other scripts take the paths as given.

### Rectangular boxes

`cocomo/diffusion.py`, `cocomo/kick.py` and `opep/main.py` take a cubic box, `--box L`, or a rectangular one with
three different sides, `--box LX LY LZ`, in nm (`shear.py` and `poiseuille.py` already take `--box LX LY` and
`--height`). `--box 20` and `--box 20 20 20` give the same run, file by file.

```bash
python $EX/opep/main.py --preset ubiquitin --box 20 20 40             # 40 x 40 x 80 nodes of 0.5 nm
python $EX/cocomo/diffusion.py --preset sod1 --box 15 15 30
python $EX/cocomo/kick.py --preset ubiquitin --nodes 30 30 60          # 9 x 9 x 18 nm, nodes of 0.3 nm
python $EX/opep/main.py --preset ubiquitin --box 20 21.3 40 --no-lb    # no fluid: any sides
```

- **With the fluid each side must be a whole number of lattice spacings** (`--spacing`): the lattice fills the box
  with cubic cells, $`\Delta x = L_x/n_x = L_y/n_y = L_z/n_z`$, which the plugin requires
  ([getting started](../docs/user_guide/getting_started.md#what-each-part-does)). Each side is checked alone, within
  a relative $`10^{-9}`$, and never changed: a side that is not a whole number of spacings stops the script, which
  names it and gives the two nearest valid sides. Without fluid (`--no-lb`) the sides only have to be finite and
  positive. The nodes along each axis are printed with the box, `40 x 40 x 80` (`40^3` for a cubic box).
- `kick.py` also takes the nodes instead of the box, `--nodes N` or `--nodes NX NY NZ`; the box is then the nodes
  times the spacing. `--box` and `--nodes` exclude each other.
- **Periodic images.** The scripts warn, without stopping, when a chain of the starting structure may interact with
  its own periodic image: when its extent along an axis plus the cutoff of the model (3 nm in COCOMO2, 1 nm in
  OPEP8) exceeds the side along that axis, or when its size (twice the largest distance of a bead from the centre of
  the chain) plus the cutoff exceeds the shortest side, since the extent along an axis changes as the chain rotates.
  It is a prudent check on the starting structure, not a proof that the chain meets its image. A short side is also
  limited by OpenMM, which stops if the cutoff exceeds half of it.
- A restart needs the same box: with another box the System differs and the restart stops (`<prefix>_inputs.json`).
- **Diffusion.** In a periodic box the diffusion coefficient is smaller than in an infinite fluid, by the flow that
  returns through the periodic images; in a rectangular box by a different amount along each axis, and along the
  short sides of an elongated box it can even be larger. `msd.py --finite-size` adds the correction of each axis
  ([cocomo/finite_size.py](cocomo/finite_size.py), [the user guide](../docs/user_guide/finite_size.md)):
  `python $EX/cocomo/msd.py sod1_lb_on_com.txt --finite-size --box 15 15 30 --temperature 298 --viscosity 5.0175
  --density 1000`.

### The structure files: all-atom and one bead per residue

The COCOMO2 scripts and `opep/main.py` read a structure in two forms, given by two options that exclude each other:
- `--all-atom FILE`, an all-atom PDB file, reduced to one particle per residue by the mapping of the model:
  COCOMO2 puts it at the alpha carbon (`cocomo2.alpha_carbon_beads()`), OPEP8 at the geometric centre of the heavy
  atoms of the side chain, or at the alpha carbon for GLY, ALA and PRO (`opep8.side_chain_beads()`). Only the ATOM
  records of the first model are read, with the first alternate location. A residue is a chain identifier (or segment
  identifier) with a residue number and an insertion code; a residue whose records come back after those of other
  residues, as in two chains with the same identifier one after the other, is an error, and so is a file with one
  record per residue, which is not all-atom (it is read with `--pdb`).
- `--pdb FILE`, one particle per residue from any source, whatever the name of its atoms (`read_beads()`): the
  positions are used as they are. A file with more than one record for a residue (same chain, residue number and
  insertion code), as an all-atom file, stops the script with a pointer to `--all-atom`; a residue number that comes
  back after other residues of its chain is also an error. Records without residue numbers are not checked.

`--write-beads FILE` (in `cocomo/diffusion.py` and `opep/main.py`) writes the particles, centred in the box, to a
file that `--pdb` of both models reads: one ATOM record per residue named CA, numbered from 1 in each chain, with
the chain as chain identifier (its first character) and segment identifier (its first four characters), after a
line that names the model and its mapping, for example
`REMARK   1 openmm-lbm beads: COCOMO2, alpha carbons`. Two different chains one after the other with the same
first four characters, or a chain of more than 9999 residues, cannot be written so that they are read back: they
are an error.

A file of one model given to the other with `--pdb` keeps its positions, and the script prints a warning: the two
models place their particles differently (in ubiquitin, 1UBQ, 0.26 nm apart for the median residue with a side
chain, 0.19-0.36 nm for 80 % of them, 0 for GLY, ALA and PRO), and from alpha carbons the side chains cannot be
rebuilt. This is meant to continue a configuration, for example an equilibrated condensate, with
the other model, followed by a minimization and an equilibration. Without `--reference` the elastic network of the
folded domains then takes its distances from these positions, those of the other model, and the exposure of COCOMO2
needs the surface of the all-atom structure (`--surface`); with `--reference` the folded domains keep the geometry
of an all-atom structure, mapped by the model of the run (next section). For a new protein start from the all-atom
file.

### The reference structure of the folded domains

The elastic network of a folded domain holds it near a reference geometry, and in COCOMO2 the exposure scaling takes
the solvent accessible surface of every residue in that geometry. By default the reference is the starting structure
(`--pdb` or `--all-atom`), with the surfaces of `--surface`. `--reference FILE`, in the four COCOMO2 scripts and in
`opep/main.py`, takes it from another structure, all-atom, for example the crystal structure of the protein, while
the starting positions still come from `--pdb` or `--all-atom`. The two are then independent: a configuration that
does not hold the native geometry in the mapping of the model of the run, a condensate or a run of the other model,
keeps that geometry in its folded domains.

- **Mapping.** The reference is reduced to one particle per residue as `--all-atom` reduces a structure in the model
  of the run: at the alpha carbons in COCOMO2, at the centres of the side chains (alpha carbons for GLY, ALA and PRO)
  in OPEP8. The elastic network takes its distances from these positions, with the rules of the model (which pairs,
  cutoff, constant). Functions `read_reference()` and `map_residues()` of `cocomo2.py` and `opep8.py`.
- **Surfaces (COCOMO2).** The surface of every residue is computed from the heavy atoms of the reference as
  `surface.py` computes it (Shrake and Rupley, the radii of Bondi, a probe of 0.14 nm, 960 points per atom), each
  chain alone, the other chains left out as with `surface.py --chain`: the exposure describes the folded structure of
  each protein, and the contacts between proteins are the nonbonded terms of the model (`residue_surfaces()`). Only
  the chains with a folded domain are computed. On 1UBQ the surfaces are those of `surface.py`, value by value.
  `--surface`, if given, gives the surfaces instead, while the elastic network still comes from the reference: for
  example the surfaces of a complex, computed by `surface.py` with all its chains, whose contacts then hide part of
  the surface.
- **Checks.** The reference must hold the residues of the structure one by one: the same chains in the same order,
  with the same identifiers (segment identifier, or chain identifier) and the same lengths, the same amino acid at
  every position, and every residue with its heavy atoms, by their names in the PDB, and no others but the second
  oxygen of the C-terminal residue. The C-terminal oxygens may also have the names of CHARMM (OT1, OT2) or of
  GROMACS (OC1, OC2), and CD1 of ILE the name CD of CHARMM (`HEAVY_ATOMS`, `TERMINAL_OXYGENS`). A file with one
  record per residue is refused. Every folded domain, of the exposure and of the elastic network, must lie inside one
  chain (this holds without `--reference` too). Otherwise the script stops and says where (`check_reference()`,
  `check_domains()`). Residue numbers are not
  compared, since `--write-beads` numbers the residues from 1 in each chain. A reference with missing residues, for
  example the disordered tails that a crystal structure lacks, or with missing atoms, must be completed first.
- **Several proteins.** The reference holds every chain of the structure. Since the elastic network and the surfaces
  are computed chain by chain, where the chains sit in the reference does not matter: for a condensate of many copies
  of a protein, the native structure repeated once per copy, with the identifiers of the structure, is a reference.
- **Output.** The scripts print a line that starts with `Reference`, with the mapping and, for every domain of the
  elastic network, the RMSD between the starting structure and the reference after the best superposition
  (`domain_rmsd()`; the mean and the largest for more than three domains). It includes the difference of the mappings:
  ubiquitin started from the beads of the other model gives 0.264 nm over the domain 1-72.
- **Restart.** The System is built again from the same files: give `--restart` the same `--reference`. The anchors
  of the restraints are the starting positions, not the reference. `diffusion.py`, `shear.py`, `poiseuille.py` and
  `opep/main.py` write at the start of a run `<prefix>_inputs.json`, with the SHA-256 of the input files (`--pdb`,
  `--all-atom`, `--reference`, `--surface`, `--domains`, `--enm-domains`, `--restrain-file`), of the System,
  serialized without the version of OpenMM, and of the integrator; a restart stops when a file, the System or the
  integrator differs, so that a reference, a surface, a domain, the anchors of the restraints or the time step (and,
  with `--no-lb`, the temperature, the friction and the seed of the Langevin dynamics, which are in the integrator,
  not in the System) cannot change silently between the jobs of a run. Without the record, a run started before it
  existed, the restart only warns. The comparison is exact, without tolerance: the distances of the elastic network
  and the surfaces are computed by the script, and on another machine, or with another version of NumPy, they may
  differ in their last digits; the restart then stops, so continue a run on the machine where it started.
- Without `--reference` the runs are those of before, file by file.

For example, ubiquitin with the beads of COCOMO2 (at the alpha carbons, `ubq_cocomo.pdb`, from a COCOMO2 run) continued
with OPEP8, and the reverse, with the elastic network of 1UBQ in the mapping of the model of the run:

```bash
python $EX/opep/main.py --pdb ubq_cocomo.pdb --domain 1 72 --reference $EX/opep/data/1ubq.pdb --box 10 --steps 2000
python $EX/cocomo/diffusion.py --preset smoke --pdb ubq_opep.pdb --domain 1 72 --reference $EX/opep/data/1ubq.pdb
```

In the first run OPEP8 builds 266 elastic bonds from the side chains of 1UBQ; from the alpha carbons of the starting
structure it would build 315.

### cocomo/cocomo2.py

The COCOMO2 model (Jussupow, Bartley, Lapidus, Feig, J. Chem. Theory Comput. 21, 2095 (2025)) written
for these examples from the description in the article: bonds, angles, elastic network, a 10-5
short-range potential with cation-pi and pi-pi terms, Debye-Hueckel electrostatics, scaling of the
nonbonded terms by the solvent exposure. The text at the top of the file gives every term and
parameter. `read_beads()`, `exposure()`, `elastic_network()` and `create_system()` can be used for other
proteins, and `chain_ranges()`, `read_domains()`, `read_surfaces()` and `folded_domains()` for structures with
several chains ([several proteins in one structure](#several-proteins-in-one-structure)). `restrained_particles()`
and `restraint_force()` give the restraints of `--restrain` (see [running an example](#running-an-example)), which
are not part of the model; `create_system()` adds them when it is given particles to hold. `read_reference()`,
`residue_surfaces()` and `domain_rmsd()` give the reference structure of `--reference`
([the reference structure](#the-reference-structure-of-the-folded-domains)).

The box of the scripts, cubic or rectangular ([rectangular boxes](#rectangular-boxes)), comes from six functions:
- `box_sides(box)`: the three sides in nm, as an array, from one number (a cubic box) or three; every side must be
  finite and positive;
- `lattice_nodes(box, spacing)`: the nodes along $`x`$, $`y`$ and $`z`$ of the lattice of cubic cells of side
  `spacing` that fills the box. Each side must be a whole number of spacings, within a relative $`10^{-9}`$, and is
  never changed: the error names the side and the two nearest valid sides;
- `box_vectors(box)`: the three periodic box vectors of the rectangular box, for `setDefaultPeriodicBoxVectors()`
  and the Topology;
- `box_text(box)` and `grid_text(nodes)`: the box and the lattice in the printed summary, `20 nm` and `40^3` for a
  cube, `20 x 20 x 40 nm` and `40 x 40 x 80` otherwise;
- `periodic_image_warnings(positions, chains, box, cutoff)`: the warnings, as text, for the chains of the starting
  structure that may interact with their own periodic images (extent along an axis, or size, plus the cutoff in nm,
  against the sides). It is a prudent check, not a proof; a chain near the images of other chains is not reported,
  since that is the periodic system.

Other functions serve the scripts and can be reused with them:
- `read_residues(path)`: the residues of an all-atom PDB file, as (chain, number, name, heavy atoms with element and
  position in Å), the reader of `--all-atom` and `--reference`;
- `check_one_per_residue(path, names, chains, numbers)`: stops at a file that is not one particle per residue, for
  example an all-atom file given to `--pdb`;
- `warn_mapping(path, remark)`: the warning for a file written by `write_beads()` of the other model;
- `restraint_summary(restrained, k)` and `reference_summary(...)`: the lines `Restraints:` and `Reference` that the
  scripts print.

The surface file given to `exposure()` holds, for each residue, its solvent accessible surface area in nm²,
computed from the all-atom structure of the protein with atomic radii, as in COCOMO2: the reference surfaces
of the residues in `cocomo2.RESIDUES` are of the same kind. `ubiquitin.surface` is such a file. `sod1.surface`,
instead, was computed from the coarse-grained structure `sod1.pdb`, with one sphere of radius 0.2 nm per bead
(the default radius of Biopython for an atom that is not a chemical element) and a probe of 0.14 nm; the SOD1
presets use it.

`surface.py` writes such a file from an all-atom PDB file, by the method of Shrake and Rupley with the van der
Waals radii of Bondi and a probe of 0.14 nm, one area per residue in nm², in the order of the residues:

```bash
python $EX/cocomo/surface.py protein.pdb --output protein.surface
```

`--probe` sets the radius of the probe in nm (default 0.14, water), `--points` the points on the sphere of each atom
(default 960), `--chain` the chains to keep (the others are left out, as if absent), and `--list` also prints the
residue, its number and its area on the standard error.
Hydrogen atoms, water and residues that are not amino acids are left out (`--hydrogens` keeps the hydrogens). An
atom whose element is not in the table of radii stops the script, so a coarse-grained file gives an error instead
of a surface. The coarse-grained model must have one bead for each residue of the file, in the same order. With
the default 960 points per atom the error on the area of an atom is 0.14 % of its sphere on average, at most
0.7 %; on dihydrofolate reductase (OpenMM's `5dfr_minimized.pdb`, 159 residues) the total is 89.8 nm².

#### Folded domains in the scripts

`diffusion.py`, `kick.py`, `shear.py` and `poiseuille.py` choose the folded domains with the same options and rules.
A folded domain has two parts: the exposure scaling of its nonbonded terms, and the elastic network that holds it
folded. Each script prints, at the start of the run, the domains of both in the numbering of the whole structure:
check them there.

Default domains, those of the default structures:

| Script and structure | Exposure scaling | Elastic network |
|---|---|---|
| `diffusion.py --preset sod1`, `sod1-g30`, `smoke` (SOD1, 110 beads) | 1-108 | 2-109 |
| `diffusion.py --preset rlp` (disordered, 166 beads) | none | none |
| `kick.py --preset sod1` | 1-108 | 2-109 |
| `kick.py --preset ubiquitin` (76 beads) | 1-76 | 1-76 |
| `kick.py --preset peptide` (GRGDSPYS, 8 beads) | none | none |
| `shear.py`, `poiseuille.py` (SOD1 by default) | 1-108 | 2-109 |
| any script with `--pdb` | none | none |

Options:

- **One range of the whole structure** (residues counted from 1 in the whole structure, both included):
  - `--domain FIRST LAST` alone sets both parts to that range;
  - `--domain` and `--enm-domain` set each part to its range;
  - `--enm-domain FIRST LAST` alone sets the elastic network and keeps the default exposure scaling (1-108 for
    SOD1; none for a structure given with `--pdb`).
- **A file with the domains of every chain** (residues counted from 1 inside each chain, one line per chain,
  [several proteins in one structure](#several-proteins-in-one-structure)):
  - `--domains FILE` sets both parts;
  - `--domains` and `--enm-domains` set each part from its file;
  - `--enm-domains FILE` alone sets the elastic network only, without exposure scaling: the files replace the
    default domains of the structure.
- Ranges and files cannot be mixed. With `--pdb` nothing comes from the default structure: a structure without domain
  options is a disordered protein (no exposure scaling, no elastic network), and a structure with folded domains
  needs `--surface` or `--reference`.
- Every domain, a range or a line of a file, must lie inside one chain of the structure: a range that crosses from
  one chain to the next, or goes beyond the structure, stops the script (`check_domains()`).
- SOD1 has two different default ranges, 1-108 for the exposure and 2-109 for the elastic network; `--domain 1 110`
  gives one range of the whole chain to both.

In their first versions on `main`, `shear.py` and `poiseuille.py` did not follow these rules: `--domain` alone left
the elastic network on 2-109, and `--enm-domain` alone removed the exposure scaling. Now the four scripts behave the
same; the runs with the default domains have not changed.

### opep/main.py and opep/opep8.py

The OPEP8 coarse-grained model of proteins, with one particle per residue, and a short run of a protein in the
fluid. The folded domains follow OPEPv7 (S. Timr, S. Melchionna, P. Derreumaux, F. Sterpone, J. Phys. Chem. B 127,
3616 (2023)); OPEP8 adds the disordered regions, with their own types of residue. `opep8.py` holds the model: the
text at the top of the file gives every term and parameter, and the parameters are in the file. It stands alone: the
functions that read the structure and the domains, and those of the restraints, are the same as in `cocomo2.py`,
copied into it. `main.py` runs the model in the fluid.

```bash
python $EX/opep/main.py --all-atom protein.pdb --domains protein.domains --write-beads protein_opep.pdb
python $EX/opep/main.py --pdb protein_opep.pdb --domains protein.domains --steps 100000 --dcd protein.dcd
```

- **Structure.** `--all-atom` reads an all-atom PDB file and puts one particle per residue at the geometric centre of
  the heavy atoms of the side chain, or at the alpha carbon for GLY, ALA and PRO. The side chain is every heavy atom
  but N, CA, C, O and the C-terminal oxygens, OXT, or OT1 and OT2 in the files of CHARMM, OC1 and OC2 in those of
  GROMACS. Only the ATOM records of the first
  model are read; hydrogens and alternate locations other than the first are left out. Missing residues are not
  detected: the particles on the two sides of a gap are bonded. `--write-beads` writes the particles, centred in the
  box, to a PDB file that `--pdb` reads back with `read_beads()`, the same as in `cocomo2.py`. The chains follow the
  same rules as in the COCOMO2 scripts ([several proteins in one structure](#several-proteins-in-one-structure)), and
  the files as in [the structure files](#the-structure-files-all-atom-and-one-bead-per-residue).
- **Reference structure.** `--reference FILE` takes the elastic network of the folded domains from an all-atom
  structure of reference, with its particles at the centres of the side chains, instead of the starting structure:
  [the reference structure](#the-reference-structure-of-the-folded-domains).
- **Folded domains.** `--domain FIRST LAST` gives one domain in the numbering of the whole structure, `--domains
  FILE` the domains of every chain, in the format of the COCOMO2 scripts. A residue inside a domain has the type of
  its amino acid; outside the domains it has the type of a disordered region (DARG, DASP, ...), except GLY, ALA and
  PRO. Without a domain the whole protein is disordered.
- **Model.**
  - An elastic network holds each folded domain: every pair of the domain closer than 0.8 nm in the starting
    structure, or in the reference structure of `--reference`, consecutive residues included, with
    k = 2092 kJ/mol/nm² (5 kcal/mol/Å²).
  - Harmonic bonds of 0.38 nm, k = 1000 kJ/mol/nm², join the consecutive residues of a chain that do not both lie
    in the same domain: along the disordered regions and at their junctions with the domains.
  - There are no angles and no dihedrals.
  - The nonbonded terms have three forms, 12-6, opep and opem, chosen by the pair of types, with a periodic cutoff at
    1 nm. 12-6 is shifted to zero at the cutoff; opep and opem are switched off between 0.9 and 1 nm with the
    switching function of CHARMM, a polynomial in r², written in the expression of the `CustomNonbondedForce` (it is
    not the switching function of OpenMM).
  - Only the pairs joined by a bond or by the elastic network are excluded.
- **Masses.** The masses of the parameter set are 55.04 Da for GLY, ALA and PRO, 75.07-75.22 Da for the other
  residues and 102.14 Da for CYS. They are not the masses of the amino acids.
- **Run.** `main.py` minimizes the energy, sets the velocities at the temperature and runs `--steps` steps with
  the `VerletIntegrator`; LBMForce is the thermostat. With `--no-lb` there is no fluid and the
  `LangevinMiddleIntegrator` runs at the same friction and temperature. It prints the energy of the bonds, of the
  elastic network and of the nonbonded terms before and after the minimization, then step, potential energy and
  temperature every `--report` steps. Defaults: 310 K, friction 10/ps, viscosity 0.696 nm²/ps and density
  993.3 kg/m³ (water at 310 K and 1 atm), lattice spacing 0.5 nm, time step 10 fs, box 20 nm, 1000 steps.
- **Parameter sets.** `--preset ubiquitin` runs ubiquitin, from the all-atom structure of the PDB entry 1UBQ
  (`opep/data/1ubq.pdb`), with the folded domain 1-72 and the flexible C-terminal tail 73-76, in a box of 20 nm for
  100 ns; `--preset smoke` runs it in a box of 10 nm for 2000 steps. Of the four residues of the tail, LEU 73 and
  ARG 74 take a disordered type and the two GLY keep theirs: the run has folded and disordered residues, and the
  pairs between them with the parameters of the disordered regions. Options on the command line take the place of
  those of the preset, and a structure given with `--pdb` or `--all-atom` replaces that of the preset with its
  domain.
- **Walls and flows.** `--flow couette` or `--flow poiseuille` runs the protein in the flow of `cocomo/shear.py` or
  `cocomo/poiseuille.py`, with the functions of [fluid/flow.py](#fluidflowpy). The flow is along $`x`$ and sheared
  along $`z`$, so the third side of `--box` is the height; $`x`$ and $`y`$ stay periodic.
  - `couette`: the faces $`z = 0`$ and $`z = L_z`$ are open and move along $`x`$ with $`-v`$ and $`+v`$
    (`--velocity`, default 0.5 nm/ps). The protein starts on the plane where the flow is at rest,
    $`(n_z - 1)\Delta x/2`$, and turns with the vorticity of the flow ([cocomo/shear.py](#cocomoshearpy)); a particle
    that crossed a face would be coupled to the fluid next to the opposite face, which moves the other way.
  - `poiseuille`: the plane of nodes $`k = 0`$ is solid, with bounce-back walls at $`\Delta x/2`$ and
    $`(n_z - 1/2)\Delta x`$, and a uniform acceleration drives the fluid with the speed $`v`$ (`--velocity`) on the
    centre line, the middle of the box, where the protein starts ([cocomo/poiseuille.py](#cocomopoiseuillepy)); a
    particle that reaches a wall has its velocity reversed.

  `--position DZ` starts the centre of the structure $`DZ`$ nm above (negative: below) the plane at rest or the
  centre line, and the script stops when a particle would start within one lattice spacing of a face or wall.
  `--wall-potential wca` or `hertz`, with `--wall-epsilon` and `--wall-sigma`, adds the repulsive potential of the two
  faces or walls on every particle ([cocomo/shear.py](#cocomoshearpy), Wall potential), in force group 5, outside the
  energies printed around the minimization; `--velocity 0` gives faces or walls at rest. The fluid starts with the
  steady profile and the particles with the flow at their height. A flow faster than Mach 0.1 of the lattice
  (2.9 nm/ps with the default lattice) is refused; 1 nm/ps or less is better (`cocomo/shear.py`, Speed).
  `<prefix>_temperature.txt` then has the temperature of the particles relative to the flow at their height, as in
  `cocomo/poiseuille.py`, and `<prefix>_profile.txt` the mean velocity $`u_x`$ of the fluid on each plane of nodes
  every `--profile` steps (default 10000; 0 = none). The centre of mass is in `<prefix>_com.txt`, as without a
  flow: `main.py` does not write the motion file of `shear.py` and `poiseuille.py` (the flow at the centre of mass,
  the rotation), and the flow at a height is `couette_profile()` or `poiseuille_profile()` of `flow.py`. The flow
  needs the fluid: `--flow` cannot be used with `--no-lb`, and `--velocity`, `--position`, `--profile` and the
  options of the wall potential work only with `--flow`.
- **Files**, as in `cocomo/diffusion.py`, with the prefix given by `--output` (default `<preset>_lb_on`, or
  `opep8_lb_on` without a preset, then `_centered`, `_fluct` and the stencil as in `cocomo/diffusion.py`, and
  `_couette` or `_poiseuille` with `--flow`; `_lb_off` with `--no-lb`): the trajectory `<prefix>.dcd` (or the file
  given by `--dcd`), `<prefix>.log`, `<prefix>_temperature.txt`, `<prefix>_com.txt` and, with several chains,
  `<prefix>_com_<k>.txt`, the input of `cocomo/msd.py`; `<prefix>_fluid_temperature.txt` with a fluctuating fluid;
  `<prefix>_profile.txt` with `--flow`; the final state in
  `<prefix>_final.xml` and `<prefix>_fluid.npz`; the checkpoint `<prefix>.chk` every `--checkpoint` steps (default
  100 reports); `<prefix>_inputs.json`, the SHA-256 of the input files, of the System and of the integrator, which
  a restart checks; with `--vtk N` the fluid and the particles for ParaView.
- **Restart.** The same command with `--restart` continues from the last checkpoint up to `--steps`, as an
  uninterrupted run would: the text files and the collection of VTK files, `<prefix>.pvd`, are cut at the step of
  the checkpoint and continued, and the trajectory continues in `<prefix>_<step>.dcd`. The restart stops if the
  input files, the System or the integrator differ from those recorded at the start in `<prefix>_inputs.json`
  ([the reference structure](#the-reference-structure-of-the-folded-domains), Restart).
- **Starting structure.** The particles of a crystal structure overlap where side chains are in contact; for the SOD1
  dimer of the PDB entry 4XCR the nonbonded energy starts near 2e4 kJ/mol. The minimization removes it.
- **Functions.** The functions of `opep8.py`, `side_chain_beads()`, `read_beads()`, `write_beads()`,
  `chain_ranges()`, `read_domains()`, `centred()`, `residue_types()`, `chain_bonds()`, `elastic_network()`,
  `read_reference()`, `pair_parameters()`, `nonbonded_force()` and `create_system()`, can be used in other scripts.
  `create_system()` puts the bonds, the elastic network and the nonbonded terms in force groups 0, 1 and 2, and
  `energies(context)` gives the potential energy of each of the three, in kJ/mol. `amino_acid(kind)` gives the amino
  acid of an OPEP8 type (ARG for ARG and DARG). The functions of the box, `box_sides()`, `lattice_nodes()`,
  `box_vectors()`, `box_text()`, `grid_text()` and `periodic_image_warnings()`, `restrained_particles()`,
  `restraint_force()`, `read_residues()`, `check_one_per_residue()` and `warn_mapping()` are copies of those of
  `cocomo2.py` ([cocomo/cocomo2.py](#cocomococomo2py)), so that `opep8.py` stands alone. `restraint_summary()` and
  `reference_summary(path, positions, reference, domains)` print the same lines for OPEP8, which has no surfaces.

For example, SOD1 from the coarse-grained file of the COCOMO2 examples, held by an elastic network over the whole
chain (its particles are those of the COCOMO2 model, not the centres of the side chains that `--all-atom` computes,
which is enough for a check):

```bash
python $EX/opep/main.py --pdb $EX/cocomo/data/sod1.pdb --domain 1 110 --box 10 --steps 2000
```

and ubiquitin in a Poiseuille channel 24.5 nm wide, 2 nm below the centre line, kept off the walls by a repulsive
potential:

```bash
python $EX/opep/main.py --preset ubiquitin --box 25 --flow poiseuille --position -2 --wall-potential wca
```

### plot.py

Plots two columns of the text files written by the examples, one curve per file, and saves the figure as a PNG
image, so that it also works on a computer without a display (it needs matplotlib). Columns are numbered from 1 and
lines that start with `#` are skipped. `--x` and `--y` choose the columns (default 1 and 2), `--logx` and `--logy`
make an axis logarithmic, `--xlabel` and `--ylabel` label the axes, and `--output` names the image (default
`plot.png`):

```bash
python $EX/plot.py kick_bead_lb_on.txt kick_bead_lb_off.txt --x 1 --y 5 --logy --output kick.png
```

### Data

| File | Content | Source |
|---|---|---|
| `cocomo/data/sod1.pdb` | SOD1 coarse grained with one bead per residue (110 beads, positions in Angstrom) | prepared by the IBPC group (L. E. Coronas-Serna, F. Sterpone) for the thermal-diffusion runs of SOD1 with COCOMO2 |
| `cocomo/data/sod1.surface` | solvent accessible surface of each residue of `sod1.pdb`, in nm², computed from the coarse-grained structure (see cocomo2.py above) | same |
| `cocomo/data/GRGDSPYS.pdb` | the peptide GRGDSPYS, one bead per residue | IBPC group |
| `cocomo/data/ubiquitin.pdb`, `cocomo/data/ubiquitin.surface` | ubiquitin, one bead per residue at the C-alpha positions, and the solvent accessible surface of each residue in nm² | same |
| `cocomo/data/rlp.pdb` | an intrinsically disordered protein of 166 residues, one bead per residue | IBPC group |
| `opep/data/1ubq.pdb` | ubiquitin, all-atom structure at 1.8 Å resolution | PDB entry 1UBQ (S. Vijay-Kumar, C. E. Bugg, W. J. Cook, J. Mol. Biol. 194, 531 (1987)), from the RCSB Protein Data Bank, CC0 |

