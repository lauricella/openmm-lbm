# The lattice

This page explains how the lattice is built from the System and the integrator, how to read the fluid
fields node by node, how to choose the parameters, and how the plugin keeps the fluid in the regime
where the model is accurate. The model itself is described in [theory.md](../theory.md).

## Quick recipe

For coarse-grained proteins in water, with one bead per residue, these choices work and are those of the
examples. The rest of this page explains each of them. The two physical inputs to give in every script are the
kinematic viscosity, in nm²/ps, and the temperature, in K; the parameters of the lattice, the relaxation time
$`\tau`$ and $`k_BT`$ in lattice units, follow from them with the lattice spacing and the time step, and the
plugin prints them.

| Parameter | Typical choice | Why, and the limits |
|---|---|---|
| Lattice spacing $`\Delta x`$ | 0.5 nm | about the size of a residue bead. Each bead is coupled to its nearest node |
| Time step $`\Delta t`$ | 0.01 ps (10 fs) | the time step of the coarse-grained model; it is also the lattice time step |
| Box | a whole number of $`\Delta x`$ along each side; at least 3 times the size of the protein and 2 times the cutoff of the nonbonded forces | the box is periodic: a protein feels its images through the fluid |
| Kinematic viscosity | that of water at the temperature of the run: 1.0035 nm²/ps at 20 °C ($`\tau = 0.62`$ with the values above), 0.893 nm²/ps at 25 °C, 0.696 nm²/ps at 37 °C; or larger | $`\tau = 3\nu\Delta t/\Delta x^2 + \tfrac12`$ must stay between about 0.505 and 2, and below about 1.7 with coupled particles and the explicit drag ([relaxation time](#relaxation-time)) |
| Friction | 5 to 10 /ps, so that $`\text{friction}\times\Delta t = 0.05`$ to 0.1 | with the explicit drag (the default) a warning is printed above $`\text{friction}\times\Delta t = 1`$, and the drag is unstable above 2, or already below 1 for heavy beads or several beads at a node; at 0.1 or below it is accurate; for larger values use the centred drag ([choosing the drag](#choosing-the-drag)) |
| Temperature | that of the simulation, e.g. 298 K; 0 K for a run without noise | the fluid is the thermostat of the coupled particles: no other thermostat. Always set it: the default is 300 K. At 0 K there is no random force and no fluctuation, while the drag stays |
| Integrator | `VerletIntegrator(dt)` | friction and random force are part of `LBMForce` |
| Removal of the fluid momentum | every step (the default) | keeps the system at rest; set 0 for flows driven by a body force, and with open faces |
| Fluid fluctuations | off (the default), or on with the centred drag | with them $`k_BT\,\Delta t^2/(m_c\Delta x^2)`$ must stay small: $`1.3 \cdot 10^{-5}`$ for water at 300 K with the values above, against the 1/3000 validated; with $`\Delta x = 0.25`$ nm it is $`4.2 \cdot 10^{-4}`$, above it, and the Context warns ([relaxation time](#relaxation-time)) |

**Checking a new setup.** Create the Context, then:

1. print `force.getLatticeParametersInContext(context)`: $`\tau`$ must be in the range above (the plugin also
   prints a warning when it is not);
2. run a few hundred steps and print `force.getFluidMachNumber(context)`: it should stay below 0.1
   ([Mach number](#mach-number-and-stability));
3. check the temperature in the log of `StateDataReporter` (with the centred drag, that of
   `openmmlbm.LBMTemperatureReporter`): a few percent below the set temperature is normal with the explicit
   drag ([limitations](README.md#limitations-of-the-model)), much more is not.

## Geometry

The fluid fills the periodic box of the System, which must be rectangular. `setGridSize(nx, ny, nz)`
divides it into cubic cells:

- the lattice spacing is $`\Delta x = L_x/n_x`$, and $`L_y/n_y`$ and $`L_z/n_z`$ must be equal to it (to a relative
  1e-6);
- node $`(i, j, k)`$ sits at $`(i\Delta x, j\Delta x, k\Delta x)`$, with $`0 \le i < n_x`$, $`0 \le j < n_y`$ and
  $`0 \le k < n_z`$;
- the lattice is periodic in all three directions, like the box, unless you open the faces of the box
  ([open faces](api_reference.md#open-faces)).

The box is read from the default periodic box vectors of the System when the Context is created.
For a box of 15 × 15 × 7.5 nm and $`\Delta x = 0.5`$ nm:

```python
import openmm as mm
from openmmlbm import LBMForce

system = mm.System()
system.setDefaultPeriodicBoxVectors(mm.Vec3(15, 0, 0), mm.Vec3(0, 15, 0), mm.Vec3(0, 0, 7.5))
force = LBMForce()
force.setGridSize(30, 30, 15)
```

## Node indexing and NumPy arrays

Node $`(i, j, k)`$ has index $`i + n_x(j + n_y k)`$: $`i`$ varies fastest. All per-node lists use this order:

- the fields returned by `getFluidFields()`;
- the solid nodes passed to `setSolidNodes()`;
- the state returned by `getFluidState()`, which holds 19 values per node, one population after the other
  (`[q*numNodes + node]`).

Reshaped to `(nz, ny, nx)`, a list becomes an array indexed as `[k, j, i]`; the state reshapes to
`(19, nz, ny, nx)`, indexed as `[q, k, j, i]`:

```python
import numpy as np
import openmm as mm
import openmm.unit as unit
from openmmlbm import LBMForce

nx, ny, nz = 8, 6, 4
system = mm.System()
system.setDefaultPeriodicBoxVectors(mm.Vec3(4, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 2))
system.addParticle(1.0)
force = LBMForce()
force.setGridSize(nx, ny, nz)
force.setKinematicViscosity(1.0035)             # nm^2/ps, water at 20 °C
force.setTemperature(0.0)                       # K: no thermal noise
force.setInitialFluidVelocity(mm.Vec3(0.1, 0, 0))
system.addForce(force)
context = mm.Context(system, mm.VerletIntegrator(0.01), mm.Platform.getPlatformByName('Reference'))
context.setPositions([mm.Vec3(0, 0, 0)])


def fluid_arrays(force, context):
    """Density (nz, ny, nx) in Da/nm^3 and velocity (nz, ny, nx, 3) in nm/ps, indexed [k, j, i]."""
    nx, ny, nz = force.getGridSize()
    density, velocity = force.getFluidFields(context)
    rho = np.array(density.value_in_unit(unit.dalton/unit.nanometer**3)).reshape(nz, ny, nx)
    u = np.array(velocity.value_in_unit(unit.nanometer/unit.picosecond)).reshape(nz, ny, nx, 3)
    return rho, u


rho, u = fluid_arrays(force, context)
print(rho.shape, u.shape, u[2, 3, 4])           # velocity of node (i, j, k) = (4, 3, 2)

# Index and position of every node, as arrays indexed [k, j, i].
k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
index = i + nx*(j + ny*k)
dx = 0.5
x, y, z = i*dx, j*dx, k*dx
print(index[2, 3, 4], (x[2, 3, 4], y[2, 3, 4], z[2, 3, 4]))
```

Boolean masks on these arrays select sets of nodes. For example, `index[y < 1.0]` lists the nodes with $`y < 1`$ nm,
which can be passed to `setSolidNodes()` (see the [channel example](examples.md#channel-flow-between-two-walls)).

## Time step

The lattice time step $`\Delta t`$ is the step size of the `VerletIntegrator`, read when the Context is created.
The fluid advances by one lattice step at each integration step. The step size must not change
afterwards: if it does, the next step raises an exception. To use a different step size, create a new
Context.

## Units on the lattice

Internally the plugin works in lattice units. The conversions follow from $`\Delta x`$, $`\Delta t`$ and the fluid
density $`\rho_0`$ (`setFluidDensity()`). The most useful ones are listed below;
[theory.md](../theory.md#3-units-and-conversions-implemented) has the complete table.

| Quantity | Lattice unit | With $`\Delta x = 0.5`$ nm, $`\Delta t = 0.01`$ ps, water |
|---|---|---|
| velocity | $`\Delta x/\Delta t`$ | 50 nm/ps |
| lattice sound speed | $`c_s = \Delta x/(\Delta t\sqrt{3})`$ | 28.9 nm/ps |
| acceleration | $`\Delta x/\Delta t^2`$ | 5000 nm/ps² |
| mass of a cell | $`m_c = \rho_0\Delta x^3`$ | 75.3 Da |
| kinematic viscosity | $`\Delta x^2/\Delta t`$ | 25 nm²/ps |

## Relaxation time

The relaxation time is not an input: give the kinematic viscosity $`\nu`$ of the fluid, in nm²/ps, with
`setKinematicViscosity()`, and the plugin computes the relaxation time from it. The viscosity enters the model
through

```math
\tau = \frac{3\nu\Delta t}{\Delta x^2} + \frac12,
```

which must be larger than 1/2. The model is accurate for $`\tau`$ between about 0.505 and 2; outside this
range the plugin prints a warning on stderr when the Context is created. Near 1/2 the fluid is close
to the stability limit, and at large $`\tau`$ the error on the position of walls grows (see
[theory.md](../theory.md#solid-nodes-and-walls)).

Since $`\Delta t`$ is the time step of the molecular dynamics, the viscosity and the resolution are coupled:
$`\tau - \tfrac12 = 3\nu\Delta t/\Delta x^2`$. With $`\Delta t = 0.01`$ ps:

| $`\Delta x`$ | water at 20 °C, $`\nu = 1.0035`$ nm²/ps | 5 × water |
|---|---|---|
| 0.5 nm | $`\tau = 0.62`$ | $`\tau = 1.10`$ |
| 0.25 nm | $`\tau = 0.98`$ | $`\tau = 2.91`$ |

To check a choice before creating a Context:

```python
def relaxation_time(viscosity, dx, dt):
    """tau for a kinematic viscosity in nm^2/ps, a spacing in nm and a time step in ps."""
    return 3*viscosity*dt/dx**2 + 0.5


for dx in (1.0, 0.5, 0.25):
    for dt in (0.002, 0.01, 0.02):
        print('dx = %.2f nm  dt = %.3f ps  tau = %.3f' % (dx, dt, relaxation_time(1.0035, dx, dt)))
```

If $`\tau`$ is too close to 1/2, increase $`\Delta t`$ or decrease $`\Delta x`$; if it is too large, do the
opposite. Keep the viscosity of the fluid you simulate: changing it to move $`\tau`$ changes the physics (the
friction of a protein in the fluid and its diffusion follow the viscosity). Coarse-grained models sometimes use a
viscosity larger than that of water, which also moves $`\tau`$ up. Inside a Context, `getLatticeParametersInContext(context)` returns $`\Delta x`$, $`\Delta t`$ and
$`\tau`$.

**With fluid fluctuations the spacing and the time step also set their size.** The fluctuations of a node are
those of a cell of mass $`m_c = \rho_0\Delta x^3`$ at the temperature of the force, and in lattice units their size
is $`k_BT\,\Delta t^2/(m_c\Delta x^2)`$, which grows as $`\Delta t^2/\Delta x^5`$; the fluctuating fluid is stable
only while it is small. The Context prints it with the thermal Mach number $`\sqrt{3k_BT}`$ in lattice units, and
warns above 1/3000, the largest value validated. For water at 300 K and $`\Delta t = 0.01`$ ps it is
$`1.3 \cdot 10^{-5}`$ at $`\Delta x = 0.5`$ nm, but $`4.2 \cdot 10^{-4}`$ at $`\Delta x = 0.25`$ nm: a finer lattice
needs a smaller time step ([theory](../theory.md#7-fluctuating-fluid-implemented-on-all-platforms), Size of the
fluctuations).

**With the explicit drag, coupled particles need $`\tau`$ below about 1.7.** With the explicit drag at the nearest
node, the hydrodynamic part of the mobility of a particle decreases as $`\tau`$ grows. At $`\tau = 1.7`$ it is about
15% of its value at $`\tau = 1.1`$, and above $`\tau = 1.79`$ it is negative: particles then respond less to a force
than a Langevin particle with the same friction. A warning is printed when a Context with coupled particles and the
explicit drag has $`\tau > 1.7`$, except with the three-point stencil, whose hydrodynamic part stays positive. With
the centred drag this part stays positive at every $`\tau`$, but it grows
with $`\tau`$ ([theory.md](../theory.md#2-particle-fluid-coupling-implemented-on-all-platforms), self-mobility).

## Choosing the drag

`setDragScheme()` chooses between two time discretizations of the drag, with the same friction and the
same random force ([API](api_reference.md#setdragschemescheme-getdragscheme)). The choice is made when the
Context is created.

| | `LBMForce.Explicit` (default) | `LBMForce.Centered` |
|---|---|---|
| Velocities compared | particle half a step before the force, fluid before the force | particle and fluid at the time of the force |
| Stability | $`\text{friction}\times\Delta t < 2`$ is necessary, and the bound decreases with the mass of the particles at a node, $`M`$: it lies between 2 and the conservative bound $`2/(1 + M/m_c)`$, with $`m_c`$ the mass of the fluid in a cell (measured at $`\tau = 0.62`$: about 1.4 for one bead of 100 Da, 0.3 for one of 1000 Da, 0.6 for three beads of 130 Da at a node); the warning is printed only above 1 | any friction |
| Velocity with the right temperature | full step: the temperature of `StateDataReporter` | half step: the velocities of the State; `StateDataReporter` reports less |
| Requirements | none | `LBMForce` is the last force of the System; no virtual sites |
| Cost on a GPU | | 0 to 6% more |
| Same results as | version 0.1.0 | |

**With the fluctuating fluid**
([`setFluidFluctuations(True)`](api_reference.md#setfluidfluctuationsfluctuations-getfluidfluctuations)) **use the
centred drag**: its particles have the set temperature (at half steps), while the explicit drag makes them too hot
(below).

**Without fluid fluctuations use the explicit drag** (the default) in most cases: it is accurate for
$`\text{friction}\times\Delta t`$ up to about 0.1, it reproduces the results of version 0.1.0, the temperature that OpenMM
reports is right, and its particles are the closest to $`T`$ (below).

**Use the centred drag** when the explicit drag is unstable: large friction, or several heavy beads at a node. With
beads of 130 Da, $`\Delta x = 0.5`$ nm, $`\Delta t = 0.01`$ ps and $`\tau = 0.62`$, three or four beads at a node
make the explicit drag unstable already for friction above about 60 and 50/ps (measured at 0 K on the Reference
platform), where no warning is printed. The centred drag is stable for any friction.

With the centred drag measure the temperature with `openmmlbm.LBMTemperatureReporter`, which uses the
velocity that has the right temperature for each drag
([API](api_reference.md#openmmlbmlbmtemperaturereporterfile-reportinterval-force)):

```python
import openmmlbm
# simulation.reporters.append(openmmlbm.LBMTemperatureReporter('temperature.txt', 1000, force))
```

**Without fluid fluctuations both drags give particles colder than $`T`$** at the density of water, because the
fluid has no thermal fluctuations of its own ([limitations](README.md#limitations-of-the-model)). The centred drag
couples a particle to its own cell within the step, and is colder, the more so the larger
$`\text{friction}\times\Delta t`$ and the mass of the bead in units of the mass of fluid in a cell, $`m/m_c`$
($`m_c = 75`$ Da with $`\Delta x = 0.5`$ nm), while the diffusion coefficient is the same with both drags. Measured
at 298 to 300 K, each drag with its right velocity ([validation](../validation.md)):

| System | $`\text{friction}\times\Delta t`$ | $`m/m_c`$ | explicit | centred |
|---|---|---|---|---|
| free beads of 100 Da | 0.1 | 1.3 | 2 to 5% below $`T`$ | 8 to 10% below $`T`$ |
| SOD1, COCOMO2 | 0.1 | 1.3 (mean) | 1.3% below $`T`$ | 7% below $`T`$ |
| SOD1, COCOMO2 | 0.3 | 1.3 (mean) | 1% below $`T`$ | 16% below $`T`$ |
| free beads of 1000 Da | 0.1 | 13 | 15% below $`T`$ | 46% below $`T`$ |

With a fluid much heavier than the particles both give $`T`$
([theory.md](../theory.md#2-particle-fluid-coupling-implemented-on-all-platforms), temperature with a fluid
without fluctuations).

**With the fluctuating fluid only the centred drag gives $`T`$.** The thermal motion of the fluid at the node of a
particle pushes it; the reaction of the particle on its cell compensates this exactly only if the drag sees the
response of the cell within the step, as the centred drag does. The explicit drag sees it one half step late, and
its particles are too hot by about $`\text{friction}\times\Delta t\times m/(2m_c)`$, the mirror image of the deficit
above ([theory.md](../theory.md#7-fluctuating-fluid-implemented-on-all-platforms), particles in the fluctuating
fluid). Measured at 300 K with the fluctuating fluid, each drag with its right velocity
([validation](../validation.md)):

| System | $`\text{friction}\times\Delta t`$ | $`m/m_c`$ | explicit | centred |
|---|---|---|---|---|
| free beads of 100 Da | 0.05 | 1.3 | 3% above $`T`$ | $`T`$ within 0.2% |
| free beads of 100 Da | 0.1 | 1.3 | 6% above $`T`$ | $`T`$ within 0.3% |
| free beads of 100 Da | 0.2 | 1.3 | 14% above $`T`$ | $`T`$ within 0.3% |
| free beads of 1000 Da | 0.01 | 13 | 6% above $`T`$ | $`T`$ within 0.4% |
| free beads of 1000 Da | 0.1 | 13 | 56% above $`T`$ | $`T`$ within 0.1% |

With both drags the diffusion coefficient now contains the hydrodynamic contribution of the thermal flows, and
with the centred drag it follows the Einstein relation $`D = k_BT\times\text{mobility}`$.

## Velocity of the fluid

The fluid responds to the body force $`\mathbf F = \rho\mathbf g`$ with the forced velocity

```math
\mathbf u = \frac{\mathbf j}{\rho} + \frac{\mathbf g\,\Delta t}{2},
```

where $`\mathbf j`$ is the momentum density on the lattice. `getFluidFields()` returns this velocity, which is the
physical velocity of the fluid: it is the one that matches the analytical flow profiles. Without a
body force it equals $`\mathbf j/\rho`$. The Mach number uses $`\mathbf j/\rho`$.

## Mach number and stability

The Mach number $`\mathrm{Ma} = \lvert\mathbf u\rvert/c_s`$ compares the speed of the fluid with the lattice sound
speed. The model is a weakly compressible fluid: density fluctuations grow as $`\mathrm{Ma}^2`$ and the viscous
stress has an error of order $`\mathrm{Ma}^3`$. For accurate results $`\mathrm{Ma}`$ should stay below about 0.1. In
the target applications it is between 1e-3 and 1e-2: with $`\Delta x = 0.5`$ nm and $`\Delta t = 0.01`$ ps the
thermal velocity of a 100 Da bead at 298 K along one axis is $`5\times10^{-3}`$ times the sound speed, and the fluid
it drives moves slower. With fluid fluctuations the thermal velocities of the nodes count too: the largest over the
lattice is about 0.03 times the sound speed for water at 300 K with these $`\Delta x`$ and $`\Delta t`$
([theory.md](../theory.md#6-stability-checks-implemented)).

The plugin checks the largest Mach number of the fluid every 100 lattice steps. If it exceeds 0.3,
the step raises an exception that reports the step and the value. Both numbers can be changed:

- `setMachCheckFrequency(n)` checks every $`n`$ steps, and `setMachCheckFrequency(0)` disables the check;
- `setMachNumberLimit(limit)` changes the limit.

`getFluidMachNumber(context)` returns the current value at any time, for monitoring. A
[monitoring example](examples.md#monitoring-a-run-and-the-mach-number-check) shows the check at work.

## Removal of the fluid momentum

By default the plugin removes the momentum of the fluid at every step. It subtracts the centre-of-mass velocity of
the fluid, $`\mathbf u_{\mathrm{cm}} = \sum\mathbf j/\sum\rho`$, from every fluid node, before the collision of
every lattice step whose number is a multiple of the frequency. Steps are numbered by the step count of the Context
(`context.getStepCount()`): a new Context starts at 0, so the first removal happens before the first step, and a
checkpoint restores the count, so a restarted run removes the momentum at the same steps as an uninterrupted one.
The Mach number check counts steps in the same way.

- `setFluidMomentumRemovalFrequency(n)` removes it every $`n`$ steps.
- `setFluidMomentumRemovalFrequency(0)` never removes it. Use 0 for flows driven by a body force,
  otherwise the removal cancels the momentum that the force gives to the fluid. With open faces 0 is
  required: the Context is not created otherwise.

## Initial state

A new Context starts the fluid at equilibrium:

- the density of every fluid node is the density set by `setFluidDensity()`;
- the velocity of every fluid node is the velocity set by `setInitialFluidVelocity()` (zero by
  default);
- solid nodes hold no fluid.

The fluid is not part of the State or of the checkpoints of OpenMM. `Context.reinitialize()` also
restarts it from this initial state. To save and continue a run, fluid included, use
`openmmlbm.saveCheckpoint()` and `openmmlbm.loadCheckpoint()` ([restart](restart.md)); to keep only the
fluid, `getFluidState()` and `setFluidState()` ([example](examples.md#saving-and-restoring-the-fluid)).
