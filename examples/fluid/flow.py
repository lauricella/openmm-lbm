# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""Walls and imposed flows of the fluid, shared by cocomo/shear.py, cocomo/poiseuille.py and opep/main.py (--flow).

Two flows along x, sheared along z, with x and y periodic:

  Couette     the faces z = 0 (ZMin) and z = L_z (ZMax) are open DensityVelocity faces that move with -v and +v along
              x (set_couette_faces()).  The velocity of a face holds one node beyond it, at z = -dx and z = n_z dx, so
              the steady profile is linear, u_x = -v + 2 v (z + dx)/((n_z + 1) dx) (couette_profile()), with the
              shear rate 2 v/((n_z + 1) dx) (couette_shear_rate()) and zero velocity at z0 = (n_z - 1) dx/2, half a
              spacing below the middle of the box (rest_plane()).  The planes that bound the particles are halfway
              between the nodes next to the faces and those beyond them, z = -dx/2 and (n_z - 1/2) dx
              (couette_faces()).
  Poiseuille  the plane of nodes k = 0 is solid (bounce-back walls) and a uniform acceleration g drives the fluid
              along x (set_poiseuille_channel()).  The walls lie halfway between the solid plane and the first fluid
              planes, z = dx/2 and (n_z - 1/2) dx (channel_walls()), so the channel is H = (n_z - 1) dx wide and its
              centre line is at n_z dx/2, the middle of the box.  The steady profile is the parabola of the scheme
              with the uniform slip of the bounce-back walls (poiseuille_profile(); docs/theory.md, Exact Poiseuille
              flow with bounce-back); its speed v at the centre line gives g = 8 nu v/H^2 (poiseuille_acceleration()).

wall_potential() is a repulsive potential of two such planes on the particles (check_wall_arguments() gives the
default strength of the options --wall-epsilon and --wall-sigma), set_fluid_profile() starts the fluid with a steady
profile, so that the particles do not wait for the flow to build up, and check_mach() keeps the flow well below the
speed of sound of the lattice.  Two reporters write the mean velocity of the fluid on each plane of nodes along z
(ProfileReporter) and the temperature of the coupled particles relative to the flow at their height
(FlowTemperatureReporter).

The scripts that use it add this folder to sys.path: keep flow.py next to initial_state.py, whose
equilibrium_deviation() gives the populations of the starting fluid.
"""

import math

import numpy as np
import openmm as mm
import openmm.unit as unit
from openmmlbm import LBMForce

from initial_state import equilibrium_deviation

MACH_LIMIT = 0.1                   # the fastest flow, in units of the speed of sound of the lattice


def sound_speed(spacing, dt):
    """The speed of sound of the lattice, c_s = dx/(sqrt(3) dt), in nm/ps (spacing in nm, dt in ps)."""
    return spacing/(math.sqrt(3)*dt)


def check_mach(parser, velocity, spacing, dt, what):
    """Stop the script (parser.error) when |velocity| (nm/ps) is above MACH_LIMIT times the speed of sound of the
    lattice; what names what moves, with its verb ('the faces move', 'the centre line moves')."""
    cs = sound_speed(spacing, dt)
    if abs(velocity) > MACH_LIMIT*cs:
        parser.error('%s at Mach %.3f of the lattice: keep |--velocity| below 0.1 c_s = %.3f nm/ps'
                     % (what, abs(velocity)/cs, MACH_LIMIT*cs))


def check_wall_arguments(parser, args):
    """The default strength of the wall potential, and positive values."""
    if args.wall_epsilon is None:
        args.wall_epsilon = 125.0 if args.wall_potential == 'hertz' else 2.5
    if args.wall_epsilon <= 0 or args.wall_sigma <= 0:
        parser.error('--wall-epsilon and --wall-sigma must be positive')


def wall_potential(kind, epsilon, sigma, lower, upper, height):
    """A CustomExternalForce that pushes every particle away from the planes z = lower and z = upper (nm), between
    which the particles belong; upper - lower is at most height, the side of the periodic box along z.

    d is the distance of a particle from a plane, d1 = s - lower and d2 = upper - s, where s is z folded into the period
    that starts halfway across the gap between upper and the image of lower, lower + height (between two open faces
    the gap is empty; between bounce-back walls it is the solid plane), so that the potential is the same for every
    periodic image of the particle:
      wca     U(d) = 4 epsilon ((sigma/d)^12 - (sigma/d)^6) + epsilon for d < 2^(1/6) sigma, 0 beyond
      hertz   U(d) = epsilon max(0, 1 - d/sigma)^(5/2)
    epsilon in kJ/mol and sigma in nm.  Add the particles with addParticle(i, []); add the force to the System before
    the LBMForce, which the centred drag requires to be the last force."""
    energy = {'wca': 'step(rc - d1)*(4*eps*((sig/d1)^12 - (sig/d1)^6) + eps) + '
                     'step(rc - d2)*(4*eps*((sig/d2)^12 - (sig/d2)^6) + eps)',
              'hertz': 'eps*(max(0, 1 - d1/sig)^2.5 + max(0, 1 - d2/sig)^2.5)'}[kind]
    force = mm.CustomExternalForce(energy + '; d1 = s - zlow; d2 = zhigh - s; s = z - Lz*floor((z - zfold)/Lz)')
    for name, value in (('eps', epsilon), ('sig', sigma), ('rc', 2**(1/6)*sigma), ('zlow', lower), ('zhigh', upper),
                        ('zfold', 0.5*(upper - height + lower)), ('Lz', height)):
        force.addGlobalParameter(name, value)
    return force


def couette_faces(nodes_z, spacing):
    """The planes z (nm) that bound the particles between the two open faces of the Couette flow, halfway between
    the nodes next to the faces and the nodes beyond them: -dx/2 and (n_z - 1/2) dx."""
    return -0.5*spacing, (nodes_z - 0.5)*spacing


def rest_plane(nodes_z, spacing):
    """The height z0 = (n_z - 1) dx/2 (nm) where the Couette flow is at rest, half a spacing below the middle of the
    box."""
    return 0.5*(nodes_z - 1)*spacing


def couette_profile(velocity, nodes_z, spacing):
    """The steady profile u_x(z) (nm/ps, z in nm) of the Couette flow between faces that move with -v and +v along x:
    -v at z = -dx, +v at z = n_z dx."""
    def flow(z):
        """The imposed Couette profile: -v at z = -dx, +v at z = n_z dx."""
        return -velocity + 2*velocity*(z + spacing)/((nodes_z + 1)*spacing)
    return flow


def couette_shear_rate(velocity, nodes_z, spacing):
    """The shear rate 2 v/((n_z + 1) dx) of the Couette flow (1/ps); the flow turns at half of it."""
    return 2*velocity/((nodes_z + 1)*spacing)


def set_couette_faces(force, velocity):
    """Make the faces ZMin and ZMax of an LBMForce open DensityVelocity faces at the density of the fluid (set it
    first), moving with -v and +v along x (nm/ps), and keep the momentum of the fluid, as open faces require."""
    force.setFluidMomentumRemovalFrequency(0)         # required with open faces
    for face, sign in ((LBMForce.ZMin, -1.0), (LBMForce.ZMax, 1.0)):
        force.setFaceBoundary(face, LBMForce.DensityVelocity)
        force.setFaceVelocity(face, mm.Vec3(sign*velocity, 0, 0))
        force.setFaceDensity(face, force.getFluidDensity())


def channel_walls(nodes_z, spacing):
    """The planes z (nm) of the bounce-back walls of the Poiseuille channel, halfway between the solid plane k = 0
    and the first fluid planes: dx/2 and (n_z - 1/2) dx."""
    return 0.5*spacing, (nodes_z - 0.5)*spacing


def poiseuille_acceleration(viscosity, velocity, width):
    """The uniform acceleration g = 8 nu v/H^2 (nm/ps^2) that drives a Poiseuille flow of speed v (nm/ps) at the
    centre line of a channel H wide (nm), for the kinematic viscosity nu (nm^2/ps)."""
    return 8*viscosity*velocity/width**2


def set_poiseuille_channel(force, acceleration, nodes):
    """Make the plane of nodes k = 0 of an LBMForce of nodes = (n_x, n_y, n_z) solid (bounce-back walls), drive the
    fluid along x with the uniform acceleration g (nm/ps^2) and keep the momentum that g gives to the fluid."""
    force.setBodyAcceleration(mm.Vec3(acceleration, 0, 0))
    force.setFluidMomentumRemovalFrequency(0)         # keep the momentum given by the body force
    force.setSolidNodes(list(range(nodes[0]*nodes[1])))    # the plane k = 0 (node i + n_x (j + n_y k))


def poiseuille_profile(acceleration, viscosity, nodes_z, spacing, tau):
    """The steady profile u_x(z) (nm/ps, z in nm) of the scheme between the bounce-back walls of channel_walls()
    (docs/theory.md, Exact Poiseuille flow with bounce-back): the parabola g/(2 nu) (z - dx/2) ((n_z - 1/2) dx - z)
    plus the uniform slip g dx^2 (16 Lambda - 3)/(24 nu), Lambda = (tau - 1/2)/2, with tau the relaxation time of
    the lattice (getLatticeParametersInContext())."""
    walls = channel_walls(nodes_z, spacing)
    slip = acceleration*spacing**2*(16*(tau - 0.5)/2 - 3)/(24*viscosity)
    def flow(z):
        """The steady profile of the scheme between the walls (docs/theory.md, Exact Poiseuille flow with
        bounce-back)."""
        return acceleration/(2*viscosity)*(z - walls[0])*(walls[1] - z) + slip
    return flow


def set_fluid_profile(force, context, flow, nodes, spacing, dt, solid_plane=False):
    """Start the fluid of an LBMForce at its density with the velocity u_x = flow(k dx) on every plane of nodes k
    (setFluidState(), the equilibrium populations in lattice units); dt is the time step of the lattice, that of the
    integrator in the examples (ps).  With solid_plane the plane k = 0, solid in the Poiseuille channel, holds no
    fluid."""
    k = np.arange(nodes[0]*nodes[1]*nodes[2])//(nodes[0]*nodes[1])
    u = np.zeros((len(k), 3))
    if solid_plane:
        u[k > 0, 0] = flow(k[k > 0]*spacing)*dt/spacing
    else:
        u[:, 0] = flow(k*spacing)*dt/spacing
    force.setFluidState(context, equilibrium_deviation(np.ones(len(k)), u).ravel().tolist())


class ProfileReporter:
    """Mean velocity u_x of the fluid on each plane of nodes along z, averaged over x and y."""

    def __init__(self, file, interval, force, nodes, append=False):
        self._interval = interval
        self._force = force
        self._nodes = nodes
        self._out = open(file, 'a' if append else 'w')
        if not append:
            print('# time (ps), mean u_x (nm/ps) on the planes k = 0 ... %d' % (nodes[2] - 1), file=self._out)

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return {'steps': steps, 'periodic': None, 'include': []}

    def report(self, simulation, state):
        nx, ny, nz = self._nodes
        density, velocity = self._force.getFluidFields(simulation.context)
        u = np.array(velocity.value_in_unit(unit.nanometer/unit.picosecond))[:, 0].reshape(nz, ny*nx)
        print('%.3f ' % state.getTime().value_in_unit(unit.picosecond) + ' '.join('%.5f' % m for m in u.mean(axis=1)),
              file=self._out, flush=True)


class FlowTemperatureReporter:
    """Temperature of the coupled particles from their velocities relative to the imposed flow at their height, with
    the velocity that has the right temperature for the drag scheme (as openmmlbm.LBMTemperatureReporter); flow is
    the profile u_x(z) and height the side of the box along z, into which z is folded."""

    def __init__(self, file, interval, force, flow, height, append=False):
        self._interval = interval
        self._force = force
        self._flow = flow
        self._height = height
        self._particles = None
        self._out = open(file, 'a' if append else 'w')
        if not append:
            print('#"Step","Time (ps)","Temperature relative to the flow (K)"', file=self._out)

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        include = ['positions', 'velocities']
        if self._force.getDragScheme() != LBMForce.Centered:
            include.append('forces')
        return {'steps': steps, 'periodic': False, 'include': include}

    def report(self, simulation, state):
        if self._particles is None:
            self._particles = [self._force.getParticle(i) for i in range(self._force.getNumParticles())]
            self._masses = np.array([simulation.system.getParticleMass(i).value_in_unit(unit.dalton)
                                     for i in self._particles])
        x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[self._particles]
        v = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)[self._particles]
        if self._force.getDragScheme() != LBMForce.Centered:
            forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
            dt = simulation.integrator.getStepSize().value_in_unit(unit.picosecond)
            v = v + forces[self._particles]*(0.5*dt/self._masses[:, None])
        v[:, 0] -= self._flow(np.mod(x[:, 2], self._height))
        kB = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
        temperature = np.sum(self._masses[:, None]*v**2)/(3*len(self._particles)*kB)
        print('%d %.4f %.3f' % (simulation.currentStep, state.getTime().value_in_unit(unit.picosecond), temperature),
              file=self._out, flush=True)
