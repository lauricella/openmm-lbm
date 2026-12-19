# Glossary

The words used in this guide, explained briefly, with a link to where they are explained in full.

**Bead.** A coupled particle, in the words of coarse-grained models: in the protein examples there is one bead per
amino acid (residue). The examples call their coupled particles beads; `particle/thermal.py` also takes
`--particles` for `--beads`, and `particle/kick.py` the preset `particle` for `bead`.

**Body acceleration.** A uniform acceleration g applied to the whole fluid, as gravity or a pressure
gradient would: it drives a flow, for example in a channel. Set with `setBodyAcceleration()`
([lattice](lattice.md#velocity-of-the-fluid)).

**Bounce-back.** The default rule used at solid nodes: what the fluid sends into a wall comes back the way it
came, so that the fluid does not slip along the wall (no-slip) ([theory.md](../theory.md#solid-nodes-and-walls)).
The other choice is the regularized wall ([API](api_reference.md#setwallschemescheme-getwallscheme)).

**Checkpoint.** A file with everything needed to continue a simulation exactly where it stopped. OpenMM's
checkpoints do not contain the fluid; `openmmlbm.saveCheckpoint()` saves both ([restart](restart.md)).

**Context.** In OpenMM, the running simulation: a System, an Integrator and a Platform together, with the
current positions and velocities ([tutorial](tutorial.md#1-the-pieces-of-an-openmm-simulation)).

**Coupled particle.** A particle added to the force with `addParticle()`: it feels the friction and the
random force of the fluid, and the fluid feels it. The other particles do not see the fluid.

**Coupling scheme.** How the coupled particles and the fluid exchange forces. `EulerMaruyama` (the default):
friction and random force; `NVE`: friction only. For a run without noise set the temperature to 0 K instead: without
fluid fluctuations it is the same run, while with them `NVE` keeps the fluctuations of the fluid at the temperature
of the force ([API](api_reference.md#setcouplingschemescheme-getcouplingscheme)).

**Domain, domain decomposition.** With `setDomainDecomposition()` the lattice is divided into blocks, the domains,
one per MPI rank: each rank advances the fluid of its domain, on its own GPU (or CPU with the Reference platform),
and every rank holds a copy of all the
particles ([running on several GPUs](parallel.md)).

**Drag scheme.** How the drag between a particle and the fluid is computed in one time step: `Explicit` (the
default) or `Centered`, which is stable for any friction and is the one to use with fluid fluctuations
([choosing the drag](lattice.md#choosing-the-drag)).

**Euler-Maruyama.** The coupling scheme that adds friction and random force over one time step (`EulerMaruyama`):
with the explicit drag a simple explicit rule, with the centred drag a midpoint rule for the drag.

**Friction ($`\gamma`$).** How strongly a coupled particle is dragged towards the velocity of the fluid, in 1/ps.
With the explicit drag (the default) a warning is printed when the product $`\gamma\Delta t`$ is above 1; the drag
is unstable above 2, and already below 1 for heavy beads or several beads at a node, and it is best at 0.1 or below;
the centred drag is stable for any friction ([recipe](lattice.md#quick-recipe),
[choosing the drag](lattice.md#choosing-the-drag)).

**Full step, half step.** `VerletIntegrator` (a "leapfrog" integrator) stores the velocities half a step
behind the positions. The velocity at the same time as the positions, the full step, is the mean of two
consecutive stored velocities. Temperatures computed from the two differ: `LBMTemperatureReporter` uses the right ones
for the drag scheme ([examples](examples.md#temperature-of-coupled-particles)).

**Halo.** The layer of nodes one node thick around a domain (two nodes on the GPU platforms with the Keys stencil),
which belongs to the neighbouring domains: the populations
that leave a domain are pushed into it and sent to their owners, and on request the density and the velocity of these
nodes are copied there ([API](api_reference.md#setdensityhaloexchangeexchange-setvelocityhaloexchangeexchange)).

**Kinematic viscosity ($`\nu`$).** The viscosity divided by the density, in nm²/ps; for water about 1 nm²/ps.
It sets how fast velocity differences in the fluid are smoothed out. With the temperature, it is the input to give in
every script (`setKinematicViscosity()`); the relaxation time follows from it.

**Lattice, node, spacing ($`\Delta x`$).** The fluid is described on a regular cubic grid that fills the periodic box:
the points of the grid are the nodes, and $`\Delta x`$ is the distance between neighbouring nodes
([lattice](lattice.md#geometry)).

**Lattice Boltzmann.** The method used for the fluid: at every node, 19 numbers (the populations) describe
how much fluid moves in each of 18 directions, plus the fluid at rest; at every step they collide and move to the
neighbouring nodes
([theory.md](../theory.md)).

**Lattice units.** The internal units of the fluid, in which $`\Delta x`$, $`\Delta t`$ and the mass of a cell
are 1. The API uses OpenMM units, so you need them only for the state of `getFluidState()`, which is in lattice units
([lattice](lattice.md#units-on-the-lattice)).

**Mach number ($`\mathrm{Ma}`$).** The speed of the fluid divided by the speed of sound of the lattice. The model is
accurate only when it is small: below 0.1; above 0.3 (the default limit) the plugin stops
([lattice](lattice.md#mach-number-and-stability)).

**MPI, rank.** MPI is the library with which several processes, possibly on several computers, run one program
together; each process is a rank, numbered from 0. `mpirun -n 4 python run.py` starts four ranks
([running on several GPUs](parallel.md)).

**Open face.** A face of the box that is not periodic: the fluid beyond it has a velocity, a density, or both, that
you choose, to build inlets, outlets and moving plates. Set with `setFaceBoundary()`
([API](api_reference.md#open-faces)).

**Platform.** Where OpenMM computes: `Reference` (one processor core, slow, the reference for correctness),
`CUDA` and `OpenCL` (GPUs), `HIP` (AMD GPUs).

**Precision.** The number format used on a GPU platform: `single`, `mixed` (recommended) or `double`.

**Regularized wall.** The other rule at solid nodes (`setWallScheme(LBMForce.Regularized)`): the wall lies on the
solid nodes, and the fluid nodes next to them rebuild at every step the populations that come from the solid nodes,
with the thread-safe boundary condition of M. Lauricella et al., Phys. Fluids 37, 072111 (2025)
([API](api_reference.md#setwallschemescheme-getwallscheme)).

**Relaxation time ($`\tau`$).** The parameter of the lattice Boltzmann method that corresponds to the viscosity:
$`\tau = 3\nu\Delta t/\Delta x^2 + \tfrac12`$. It is not an input: the plugin computes it from the viscosity, the
lattice spacing and the time step, and `getLatticeParametersInContext()` returns it. It must stay between about 0.505
and 2, and below about 1.7 with coupled particles and the explicit drag, except with the three-point stencil
([lattice](lattice.md#relaxation-time)).

**Removal of the fluid momentum.** At regular steps the plugin subtracts the mean velocity of the fluid,
so that the fluid as a whole stays at rest ([lattice](lattice.md#removal-of-the-fluid-momentum)).

**Reporter.** In `openmm.app.Simulation`, an object that writes data every few steps: a trajectory
(`DCDReporter`), energies and temperature (`StateDataReporter`), checkpoints (`LBMCheckpointReporter`), the
temperature of the coupled particles (`LBMTemperatureReporter`), VTK files of the fluid and of the
particles (`LBMVTKReporter`).

**Solid nodes.** Nodes that hold no fluid and act as walls, set with `setSolidNodes()`
([API](api_reference.md#solid-nodes)).

**State.** In OpenMM, a snapshot of a Context: positions, velocities, forces, energies at one time.

**System.** In OpenMM, the description of what is simulated: particles with their masses, the periodic
box, and the forces.

**Temperature.** The temperature of the model, in K (`setTemperature()`), shared by the random force on the coupled
particles and the fluctuations of the fluid. Give it in every script; the default is 300 K. At 0 K nothing is
stochastic and only the drag acts ([API](api_reference.md#settemperaturetemperature-gettemperature)).

**Temperature of the fluid.** By default the fluid of this plugin has no thermal fluctuations of its own: only
the coupled particles receive a random force ([limitations](README.md#limitations-of-the-model)). With
`setFluidFluctuations(True)` the fluid fluctuates at the temperature of the force. The fluctuations of a node must
stay small for the method to be stable: the Context prints $`k_BT`$ in lattice units,
$`k_BT\,\Delta t^2/(m_c\Delta x^2)`$, and warns above the validated 1/3000; a larger spacing or a smaller time step
makes them smaller
([theory](../theory.md#7-fluctuating-fluid-implemented-on-all-platforms)).

**Time step ($`\Delta t`$).** The step of the integrator, which is also the step of the lattice: the fluid advances
once per integration step.
