# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""Run the OPEP8 coarse-grained model of proteins (opep8.py) in a lattice Boltzmann fluid.

It builds the model of a protein from an all-atom PDB file (--all-atom) or from a PDB file with one particle per
residue (--pdb, as --write-beads writes it), with the folded domains given by --domain or --domains (no domain: a
disordered protein), couples every particle to a lattice Boltzmann fluid, minimizes the energy and runs --steps
steps with the VerletIntegrator; LBMForce is the thermostat.  With --no-lb there is no fluid: OpenMM's
LangevinMiddleIntegrator, at the same friction and temperature, moves the particles without hydrodynamic
interactions.  It prints the energy of the chain bonds, of the elastic network and of the nonbonded terms before and
after the minimization, then step, potential energy and temperature every --report steps.  Defaults: 310 K, friction
10/ps, kinematic viscosity 0.696 nm^2/ps and density 993.3 kg/m^3 (--density), those of water at 310 K and 1 atm,
lattice spacing 0.5 nm, time step 10 fs, box 20 nm, nearest-node coupling (--stencil,
docs/user_guide/interpolation.md), 1000 steps, a report every 100.  The lattice spacing, time step and relaxation
time tau that the plugin uses are printed at the start.

The box is cubic, --box L, or rectangular, --box LX LY LZ (nm).  With the fluid each side must be a whole number of
lattice spacings (the lattice has cubic cells): a side that is not stops the script, which names the nearest valid
sides; without the fluid (--no-lb) any finite and positive sides.  The script warns, without stopping, when a chain
of the starting structure may interact with its own periodic image (the extent along an axis, or the size of the
chain, plus the cutoff, beyond a side of the box: examples/README.md, Rectangular boxes).

Walls and flows (--flow), as in ../cocomo/shear.py and ../cocomo/poiseuille.py and with the functions of
../fluid/flow.py.  The flow is along x and sheared along z, normal to the faces or walls, so the third side of --box is
the height; x and y stay periodic.
  couette     the faces z = 0 and z = LZ are open and move along x with -v and +v (--velocity v, default 0.5 nm/ps):
              the fluid is sheared at the rate 2 v/((n_z + 1) dx) and is at rest at z0 = (n_z - 1) dx/2, half a
              spacing below the middle of the box, where the structure starts.  A particle that crossed a face would
              be coupled to the fluid next to the opposite face, which moves the other way.
  poiseuille  the plane of nodes k = 0 is solid, with bounce-back walls at z = dx/2 and (n_z - 1/2) dx, and a uniform
              acceleration drives the fluid along x with the speed v (--velocity) on the centre line, the middle of
              the box, where the structure starts.  A particle that reaches a wall has its velocity reversed.
--position DZ starts the centre of the structure DZ nm above (negative: below) the plane at rest or the centre line;
the script stops when a particle would start within one lattice spacing of a face or wall.  --wall-potential wca or
hertz, with --wall-epsilon and --wall-sigma, adds a repulsive potential of the two faces or walls on every particle
(flow.wall_potential(); not among the energies printed around the minimization, force group 5).  --velocity 0 gives
faces or walls at rest.  The fluid starts with the steady profile of the flow, and the particles with the flow at
their height.  The speed must stay below Mach 0.1 of the lattice, 2.9 nm/ps with the default lattice (1 nm/ps or less
is better: ../cocomo/shear.py --help).  The centre of mass is in <prefix>_com.txt, as without a flow; the flow at a
height is flow.couette_profile() or flow.poiseuille_profile().  The flow needs the fluid, so --flow cannot be used
with --no-lb, and --velocity, --position, --profile and the options of the wall potential work only with --flow.

Parameter sets (--preset), which give the structure, its folded domain and the parameters of the run:
  ubiquitin  ubiquitin, all-atom structure of the PDB entry 1UBQ (data/1ubq.pdb, 76 residues), folded domain 1-72
             (the C-terminal tail 73-76 is flexible); box 20 nm, friction 10/ps, time step 10 fs,
             nu = 0.696 nm^2/ps, 100 ns, a report every 10000 steps
  smoke      the same protein in a box of 10 nm for 2000 steps, a report every 100: a quick check
Options given on the command line take the place of those of the preset; with --pdb or --all-atom the preset gives
only the parameters of the run, not its structure or domain.

Reference structure, as in the COCOMO2 scripts.  By default the elastic network of the folded domains takes its
distances from the starting structure.  --reference FILE gives instead an all-atom structure of reference, for example
the crystal structure of the protein, when the starting positions come from elsewhere (a run of the COCOMO2 model,
whose particles sit at the alpha carbons, or a condensate): the particles are placed in it as with --all-atom, at the
centres of the side chains, and the elastic network takes its distances from it (opep8.read_reference()).  The
reference must hold the residues of the structure one by one: the same chains in the same order, with the same
identifiers and lengths, the same amino acids, and every residue with its heavy atoms, by name, and no others; every
folded domain must lie inside one chain, with or without a reference.  Otherwise the script stops and says where.  It
prints the RMSD of every folded domain between the starting structure and the reference.  The starting positions,
and the anchors of the restraints, still come from --pdb or --all-atom.  A restart reads the reference again: give
it the same options.

Restraints, as in the COCOMO2 scripts.  --restrain I [I ...] holds the particles I (numbered from 1 in the whole
structure) near their starting positions, those of the structure centred in the box, with harmonic springs of
constant --restrain-k (kJ/mol/nm^2, default 1000: about 0.05 nm along each axis at 310 K) on the distance in the
periodic box (opep8.restraint_force()); --restrain-file FILE adds the numbers written in a file (separated by spaces
or new lines, "#" starts a comment), for many particles.  A restrained particle stays coupled to the fluid.  The
restraints are not among the energies printed around the minimization (force group 4).  A restart takes the anchors
again from the structure and the box: give it the same options.

Files written, with the prefix given by --output (default <preset>_lb_on, or opep8_lb_on without a preset; then
_centered with --drag Centered, _fluct with --fluid-fluctuations, _<stencil> in lower case with a stencil other than
NearestNode, _couette or _poiseuille with --flow; <preset>_lb_off with --no-lb):
  <prefix>.dcd               trajectory every --report steps (or the file given by --dcd)
  <prefix>.log               step, time, potential energy, speed (OpenMM's StateDataReporter)
  <prefix>_temperature.txt   step, time (ps) and temperature of the particles, from openmmlbm.LBMTemperatureReporter,
                             which gives the right temperature for the drag scheme; with --flow from their velocities
                             relative to the flow at their height (flow.FlowTemperatureReporter), since the flow
                             itself would add hundreds of kelvin; with --no-lb from OpenMM's StateDataReporter
  <prefix>_profile.txt       with --flow, every --profile steps (default 10000, 100 ps; 0 = none): time (ps) and the
                             mean velocity u_x of the fluid on each plane of nodes k = 0 ... n_z - 1 (nm/ps)
  <prefix>_fluid_temperature.txt
                             with --fluid-fluctuations, the temperature of the fluid every 10 reports
  <prefix>_com.txt           time (ps) and centre of mass x y z (nm), not wrapped into the box (the input of
                             ../cocomo/msd.py); with several chains also <prefix>_com_<k>.txt for chain k = 1, 2, ...
  <prefix>_final.xml, <prefix>_fluid.npz   final state of the particles and of the fluid
  <prefix>.chk               checkpoint of the whole run, fluid included, every --checkpoint steps
  <prefix>_inputs.json       SHA-256 of the input files, of the System and of the integrator, written at the
                             start; a restart stops when they differ (check_inputs())
  <prefix>_density_<step>.vti, <prefix>_velocity_<step>.vti, <prefix>_particles_<step>.vtp, <prefix>.pvd
                             with --vtk N, every N steps, the fluid and the particles for ParaView

A long run can be split into several jobs: run the same command with --restart.  The run continues from the last
checkpoint and stops at --steps, as an uninterrupted run would (docs/user_guide/restart.md); the text files and the
collection of VTK files, <prefix>.pvd, are cut at the step of the checkpoint and continued, and the trajectory
continues in a new file, <prefix>_<step>.dcd.  The restart builds the System and the integrator again and compares
them, and the input files, with those recorded at the start in <prefix>_inputs.json: a structure, reference, domain,
restraint or time step changed in between stops it.  The comparison is exact, as in ../cocomo/diffusion.py:
continue a run on the machine where it started.
"""

import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

import opep8

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
sys.path.insert(0, os.path.join(HERE, '..', 'fluid'))   # flow.py, the walls and the flows
STENCILS = ['NearestNode', 'Trilinear', 'ThreePoint', 'Keys']   # interpolation stencils of LBMForce
INPUT_FILES = ('pdb', 'all_atom', 'reference', 'surface', 'domains', 'enm_domains', 'restrain_file')   # check_inputs()
WALL_GROUP = 5                     # force group of the wall potential, outside the energies printed by opep8.energies()

# The parameters of a run without preset, and the parameter sets.
DEFAULTS = dict(box=20.0, friction=10.0, viscosity=0.696, dt=0.01, steps=1000, report=100)
UBIQUITIN = dict(all_atom='1ubq.pdb', domain=[1, 72])
PRESETS = {
    'ubiquitin': dict(UBIQUITIN, box=20.0, friction=10.0, viscosity=0.696, dt=0.01, steps=10000000, report=10000),
    'smoke': dict(UBIQUITIN, box=10.0, friction=10.0, viscosity=0.696, dt=0.01, steps=2000, report=100),
}


def describe(domains):
    return ', '.join('%d-%d' % domain for domain in domains) or 'none'


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--preset', choices=sorted(PRESETS), help='parameter set (default none)')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--all-atom', metavar='PDB', help='all-atom PDB file, converted to one particle per residue')
    source.add_argument('--pdb', help='PDB file with one particle per residue (as written by --write-beads)')
    domains = parser.add_mutually_exclusive_group()
    domains.add_argument('--domain', type=int, nargs=2, metavar=('FIRST', 'LAST'),
                         help='one folded domain, residues counted from 1 in the whole structure')
    domains.add_argument('--domains', metavar='FILE',
                         help='folded domains of every chain, one line per chain (opep8.read_domains())')
    parser.add_argument('--reference', metavar='PDB',
                        help='all-atom reference structure of the folded domains: the elastic network comes from it, '
                        'the starting positions from the structure (see above)')
    parser.add_argument('--write-beads', metavar='PDB',
                        help='write the particles, centred in the box (and moved by --position with --flow), to this '
                        'file')
    parser.add_argument('--restrain', type=int, nargs='+', default=[], metavar='I',
                        help='particles held near their starting positions by harmonic restraints, numbered from 1 '
                        'in the whole structure (see above)')
    parser.add_argument('--restrain-file', metavar='FILE', help='file with more numbers of particles to restrain')
    parser.add_argument('--restrain-k', type=float, default=opep8.RESTRAINT_K,
                        help='force constant of the restraints (kJ/mol/nm^2, default %g)' % opep8.RESTRAINT_K)
    parser.add_argument('--no-lb', action='store_true', help='no fluid: LangevinMiddleIntegrator')
    parser.add_argument('--box', type=float, nargs='+', metavar='L',
                        help='side of a cubic box, or the three sides LX LY LZ of a rectangular box (nm, default 20); '
                             'with the fluid each side must be a whole number of lattice spacings')
    parser.add_argument('--spacing', type=float, default=0.5, help='lattice spacing (nm, default 0.5)')
    parser.add_argument('--flow', choices=('none', 'couette', 'poiseuille'), default='none',
                        help='flow along x between two planes normal to z: couette, open faces that move with -/+ '
                        '--velocity; poiseuille, a channel between bounce-back walls driven by a uniform acceleration '
                        '(default none: a periodic fluid; see above)')
    parser.add_argument('--velocity', type=float,
                        help='with --flow, speed along x of the faces (couette: z = 0 moves with -v, z = LZ with +v) '
                        'or of the fluid on the centre line (poiseuille), in nm/ps (default 0.5; 0 = at rest)')
    parser.add_argument('--position', type=float,
                        help='with --flow, start of the centre of the structure along z from the plane at rest '
                        '(couette) or from the centre line (poiseuille), in nm (default 0)')
    parser.add_argument('--wall-potential', choices=('none', 'wca', 'hertz'), default='none',
                        help='with --flow, repulsive potential of the faces or walls on the particles (default none)')
    parser.add_argument('--wall-epsilon', type=float,
                        help='strength of the wall potential in kJ/mol (default 2.5 for wca, 125 for hertz)')
    parser.add_argument('--wall-sigma', type=float, help='range of the wall potential in nm (default 0.5)')
    parser.add_argument('--profile', type=int,
                        help='with --flow, steps between profiles of the fluid (default 10000: 100 ps; 0 = none)')
    parser.add_argument('--temperature', type=float, default=310.0, help='temperature (K, default 310)')
    parser.add_argument('--friction', type=float, help='friction per unit mass (1/ps, default 10)')
    parser.add_argument('--viscosity', type=float, help='kinematic viscosity (nm^2/ps, default 0.696, water at 310 K)')
    parser.add_argument('--drag', choices=('Explicit', 'Centered'), default='Explicit',
                        help='drag scheme of LBMForce (default Explicit)')
    parser.add_argument('--stencil', choices=STENCILS, default='NearestNode',
                        help='interpolation stencil of the coupling (default NearestNode)')
    parser.add_argument('--density', type=float, default=993.3,
                        help='fluid density (kg/m^3, default 993.3, water at 310 K)')
    parser.add_argument('--fluid-fluctuations', action='store_true', help='fluctuating fluid')
    parser.add_argument('--dt', type=float, help='time step (ps, default 0.01)')
    parser.add_argument('--steps', type=int, help='steps after the minimization (default 1000)')
    parser.add_argument('--report', type=int, help='steps between reports (default 100)')
    parser.add_argument('--dcd', help='trajectory file (default <prefix>.dcd)')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default 1)')
    parser.add_argument('--platform', help='OpenMM platform (default CUDA, then OpenCL, then Reference)')
    parser.add_argument('--precision', choices=('single', 'mixed', 'double'), default='mixed',
                        help='precision on CUDA, OpenCL and HIP (default mixed)')
    parser.add_argument('--output', help='prefix of the output files (see above)')
    parser.add_argument('--checkpoint', type=int,
                        help='steps between checkpoints in <prefix>.chk (default 100 reports, 0 = none)')
    parser.add_argument('--vtk', type=int, default=0,
                        help='steps between VTK files of the fluid and of the particles (default 0 = none)')
    parser.add_argument('--restart', action='store_true',
                        help='continue from <prefix>.chk, appending to the output files, up to --steps')
    args = parser.parse_args()
    if args.vtk > 0 and args.no_lb:
        parser.error('--vtk writes the fluid of LBMForce, so it cannot be used with --no-lb')
    if args.no_lb and args.fluid_fluctuations:
        parser.error('--fluid-fluctuations needs the fluid, so it cannot be used with --no-lb')
    if args.no_lb and args.flow != 'none':
        parser.error('--flow needs the fluid, so it cannot be used with --no-lb')
    given = [option for option, value in (('--velocity', args.velocity), ('--position', args.position),
                                          ('--profile', args.profile), ('--wall-epsilon', args.wall_epsilon),
                                          ('--wall-sigma', args.wall_sigma)) if value is not None]
    if args.wall_potential != 'none':
        given.append('--wall-potential')
    if args.flow == 'none' and given:
        parser.error('%s %s the faces or walls of --flow' % (', '.join(given), 'needs' if len(given) == 1 else 'need'))
    structure = args.pdb is not None or args.all_atom is not None
    preset = PRESETS[args.preset] if args.preset else {}
    if not structure and not preset:
        parser.error('give a structure (--all-atom or --pdb) or a parameter set (--preset)')
    for key, value in preset.items():
        if key in ('all_atom', 'domain'):
            if not structure and key == 'all_atom':
                args.all_atom = os.path.join(DATA, value)
            if not structure and key == 'domain' and args.domain is None and args.domains is None:
                args.domain = value
        elif getattr(args, key) is None:
            setattr(args, key, value)
    for key, value in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.output is None:
        args.output = '%s_lb_%s' % (args.preset or 'opep8', 'off' if args.no_lb else 'on')
        if not args.no_lb and args.drag == 'Centered':
            args.output += '_centered'
        if not args.no_lb and args.fluid_fluctuations:
            args.output += '_fluct'
        if not args.no_lb and args.stencil != 'NearestNode':
            args.output += '_' + args.stencil.lower()
        if args.flow != 'none':
            args.output += '_' + args.flow
    try:
        args.box = opep8.box_sides(args.box)
        if not args.no_lb:
            opep8.lattice_nodes(args.box, args.spacing)
    except ValueError as error:
        parser.error(str(error))
    if args.checkpoint is None:
        args.checkpoint = 100*args.report
    if args.checkpoint % args.report != 0:
        parser.error('--checkpoint must be a multiple of --report, so that a restart continues the reports exactly')
    if args.flow != 'none':
        from flow import check_mach, check_wall_arguments
        for key, value in (('velocity', 0.5), ('position', 0.0), ('profile', 10000), ('wall_sigma', 0.5)):
            if getattr(args, key) is None:
                setattr(args, key, value)
        check_mach(parser, args.velocity, args.spacing, args.dt,
                   'the faces move' if args.flow == 'couette' else 'the centre line moves')
        check_wall_arguments(parser, args)
    return args


def flow_planes(args, nodes):
    """With --flow, the planes z (nm) that bound the particles and the height where the centre of the structure
    starts before --position: the open faces and the plane at rest (couette), the walls and the centre line
    (poiseuille)."""
    import flow
    if args.flow == 'couette':
        return flow.couette_faces(nodes[2], args.spacing), flow.rest_plane(nodes[2], args.spacing)
    walls = flow.channel_walls(nodes[2], args.spacing)
    return walls, 0.5*(walls[0] + walls[1])


def select_platform(name, precision):
    """The named platform, or the first available of CUDA, OpenCL and Reference; the precision on CUDA, OpenCL
    and HIP."""
    for candidate in [name] if name else ['CUDA', 'OpenCL', 'Reference']:
        try:
            platform = mm.Platform.getPlatformByName(candidate)
        except mm.OpenMMException:
            if name:
                raise
            continue
        return platform, {'Precision': precision} if candidate in ('CUDA', 'OpenCL', 'HIP') else {}


class CentreOfMassReporter:
    """Time and centre of mass of the particles start ... end - 1 (default all), from positions that are not
    wrapped into the box (the same as in ../cocomo/diffusion.py)."""

    def __init__(self, file, reportInterval, masses, append=False, start=0, end=None):
        self._out = open(file, 'a' if append else 'w')
        self._reportInterval = reportInterval
        self._slice = slice(start, end)
        masses = np.asarray(masses)[self._slice]
        self._weights = masses/np.sum(masses)
        if not append:
            print('# time (ps), centre of mass x y z (nm)', file=self._out)

    def describeNextReport(self, simulation):
        steps = self._reportInterval - simulation.currentStep%self._reportInterval
        return {'steps': steps, 'periodic': False, 'include': ['positions']}

    def report(self, simulation, state):
        x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[self._slice]
        com = self._weights @ x
        print('%.3f %.6f %.6f %.6f' % (state.getTime().value_in_unit(unit.picosecond), *com), file=self._out,
              flush=True)


class FluidTemperatureReporter:
    """Temperature of a fluctuating fluid, from the velocities of its nodes (the same as in ../cocomo/diffusion.py):
    T = <m (u - <u>)^2>/kB over the fluid nodes and the three components, m = rho dx^3 the mass of a cell."""

    def __init__(self, file, reportInterval, force, spacing, append=False):
        self._out = open(file, 'a' if append else 'w')
        self._reportInterval = reportInterval
        self._force = force
        self._cellVolume = spacing**3
        if not append:
            print('# step, temperature of the fluid (K)', file=self._out)

    def describeNextReport(self, simulation):
        steps = self._reportInterval - simulation.currentStep%self._reportInterval
        return {'steps': steps, 'periodic': None, 'include': []}

    def report(self, simulation, state):
        density, velocity = self._force.getFluidFields(simulation.context)
        rho = np.array(density.value_in_unit(unit.dalton/unit.nanometer**3))
        u = np.array(velocity.value_in_unit(unit.nanometer/unit.picosecond))
        fluid = rho > 0
        du = u[fluid] - u[fluid].mean(axis=0)
        kB = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
        temperature = (rho[fluid, None]*self._cellVolume*du**2).mean()/kB
        print('%d %.2f' % (simulation.currentStep, temperature), file=self._out, flush=True)


def check_inputs(args, system, integrator):
    """Record the inputs of a run in <prefix>_inputs.json, and compare those of a restart with them: a restart must
    build the System and the integrator of the run again (docs/user_guide/restart.md).  The record holds the SHA-256
    of the input files (--pdb, --all-atom, --reference, --surface, --domains, --enm-domains, --restrain-file, those
    that the script has), of the System, serialized without the version of OpenMM, which holds the elastic network,
    the exposure, the anchors of the restraints and the parameters of the fluid and of the coupling, and of the
    integrator, which holds the time step and, with --no-lb, the temperature, the friction and the seed of the
    Langevin dynamics.  A new run writes the record; a restart stops when a file, the System or the integrator
    differs, and warns when the record, or its integrator, is missing (a run started before they were recorded).
    The check is exact: the distances of the elastic network and the surfaces, computed by the script, may differ in
    their last digits on another machine or with another version of NumPy, and a restart there stops."""
    files = []
    for key in INPUT_FILES:
        value = getattr(args, key, None)
        for path in value if isinstance(value, list) else [value]:
            if path not in (None, '-'):
                with open(path, 'rb') as data:
                    files.append(['--' + key.replace('_', '-'), path, hashlib.sha256(data.read()).hexdigest()])
    xml = re.sub(r' openmmVersion="[^"]*"', '', mm.XmlSerializer.serialize(system))
    record = {'files': files, 'system': hashlib.sha256(xml.encode()).hexdigest(),
              'integrator': hashlib.sha256(mm.XmlSerializer.serialize(integrator).encode()).hexdigest()}
    name = args.output + '_inputs.json'
    if not args.restart:
        with open(name, 'w') as out:
            json.dump(record, out, indent=1)
        return
    if not os.path.exists(name):
        print('Warning: %s is missing: the inputs of the restart are not compared with those of the run' % name,
              file=sys.stderr)
        return
    with open(name) as text:
        saved = json.load(text)
    before = [(option, digest) for option, path, digest in saved['files']]
    now = [(option, digest) for option, path, digest in files]
    if now != before:
        given = [option for option, digest in before]
        changed = ['%s %s%s' % (option, path, ' changed' if option in given else ', not given at the start')
                   for option, path, digest in files if (option, digest) not in before]
        changed += ['%s %s, not given now' % (option, path) for option, path, digest in saved['files']
                    if option not in [option for option, digest in now]]
        raise ValueError('the input files of the restart differ from those of the run, recorded in %s: %s; a restart '
                         'needs the same files' % (name, ', '.join(changed) or 'their order'))
    if record['system'] != saved['system']:
        raise ValueError('the System of the restart differs from that of the run, recorded in %s, with the same input '
                         'files: an option that defines it has changed (the domains, the restraints, the box, the '
                         'fluid, the temperature, the seed), or the scripts, or the machine' % name)
    if 'integrator' not in saved:
        print('Warning: %s does not record the integrator: its time step is not compared with that of the run' % name,
              file=sys.stderr)
    elif record['integrator'] != saved['integrator']:
        raise ValueError('the integrator of the restart differs from that of the run, recorded in %s: the time step, '
                         'or with --no-lb the temperature, the friction or the seed, has changed' % name)


def truncate(file, lastValue, column=0):
    """Remove from a text file of reports the lines whose first column is beyond lastValue."""
    if not os.path.exists(file):
        return
    with open(file) as lines:
        kept = [line for line in lines if line.startswith('#') or not line.strip() or
                float(line.split()[column]) <= lastValue + 1e-6]
    with open(file, 'w') as out:
        out.writelines(kept)


def truncate_pvd(file, lastTime):
    """Remove from a ParaView collection the files written after lastTime (ps), which a restarted run writes again."""
    if not os.path.exists(file):
        return
    with open(file) as lines:
        kept = [line for line in lines if '<DataSet ' not in line or
                float(line.split('timestep="')[1].split('"')[0]) <= lastTime + 1e-6]
    with open(file, 'w') as out:
        out.writelines(kept)


def main():
    import openmmlbm
    from openmmlbm import LBMForce
    import flow
    args = parse_arguments()
    if args.all_atom:
        names, chains, positions = opep8.side_chain_beads(args.all_atom)
    else:
        names, chains, positions = opep8.read_beads(args.pdb)
    positions = opep8.centred(positions, args.box)
    if args.flow != 'none':
        nodes = opep8.lattice_nodes(args.box, args.spacing)
        planes, rest = flow_planes(args, nodes)
        positions[:, 2] += rest + args.position - 0.5*args.box[2]
        if (positions[:, 2].min() < planes[0] + args.spacing or
                positions[:, 2].max() > planes[1] - args.spacing):
            kind = 'face' if args.flow == 'couette' else 'wall'
            sys.exit('--position %g puts the structure within one lattice spacing of a %s: the %ss are at z = %g and '
                     '%g nm and the structure spans %.1f nm along z' % (args.position, kind, kind, *planes,
                                                                       np.ptp(positions[:, 2])))
    for warning in opep8.periodic_image_warnings(positions, chains, args.box, opep8.CUTOFF):
        print('Warning: %s' % warning, file=sys.stderr)
    if args.write_beads:
        opep8.write_beads(args.write_beads, names, chains, positions, args.box)
    domains = opep8.read_domains(args.domains, chains) if args.domains else (
        [tuple(args.domain)] if args.domain else [])
    opep8.check_domains(domains, chains)
    if args.reference:                  # the geometry of the elastic network
        reference, residues = opep8.read_reference(args.reference, names, chains, domains)
    else:
        reference = positions
    types = opep8.residue_types(names, domains)
    bonds = opep8.chain_bonds(chains, domains)
    pairs = opep8.elastic_network(reference, domains)
    restrained = opep8.restrained_particles(args.restrain, args.restrain_file, len(types))
    system = opep8.create_system(types, args.box, bonds, pairs, restrained=restrained, positions=positions,
                                 restraint_k=args.restrain_k)
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]
    ranges = opep8.chain_ranges(chains)
    if args.wall_potential != 'none':                 # before the LBMForce, which must be the last force
        wall = flow.wall_potential(args.wall_potential, args.wall_epsilon, args.wall_sigma, *planes, args.box[2])
        for i in range(system.getNumParticles()):
            wall.addParticle(i, [])
        wall.setForceGroup(WALL_GROUP)
        system.addForce(wall)

    force = None
    if args.no_lb:
        integrator = mm.LangevinMiddleIntegrator(args.temperature, args.friction, args.dt)
        integrator.setRandomNumberSeed(args.seed)
    else:
        nodes = opep8.lattice_nodes(args.box, args.spacing)
        force = LBMForce()
        force.setGridSize(*nodes)
        force.setFluidDensity((args.density*unit.kilogram/unit.meter**3*unit.AVOGADRO_CONSTANT_NA).value_in_unit(
            unit.dalton/unit.nanometer**3))
        force.setKinematicViscosity(args.viscosity)
        force.setFriction(args.friction)
        force.setTemperature(args.temperature)
        force.setRandomNumberSeed(args.seed)
        if args.flow == 'couette':
            flow.set_couette_faces(force, args.velocity)
        elif args.flow == 'poiseuille':
            acceleration = flow.poiseuille_acceleration(args.viscosity, args.velocity, planes[1] - planes[0])
            flow.set_poiseuille_channel(force, acceleration, nodes)
        else:
            force.setFluidMomentumRemovalFrequency(1)
        force.setDragScheme(getattr(LBMForce, args.drag))
        force.setInterpolationStencil(getattr(LBMForce, args.stencil))
        force.setFluidFluctuations(args.fluid_fluctuations)
        for i in range(system.getNumParticles()):
            force.addParticle(i)
        force.setForceGroup(3)
        system.addForce(force)          # the last force of the System, as the centred drag requires
        integrator = mm.VerletIntegrator(args.dt)

    topology = app.Topology()
    topology.setPeriodicBoxVectors(opep8.box_vectors(args.box))
    chain = None
    for i, kind in enumerate(types):
        if i == 0 or chains[i] != chains[i - 1]:
            chain = topology.addChain(chains[i])
        topology.addAtom('CA', app.element.carbon, topology.addResidue(names[i], chain))
    platform, properties = select_platform(args.platform, args.precision)
    simulation = app.Simulation(topology, system, integrator, platform, properties)
    simulation.context.setPositions(positions)

    folded = {i for first, last in domains for i in range(first - 1, last)}
    disordered = sum(kind.startswith('D') for kind in types)
    print('%s: %d particles in %d chain%s; folded domains %s; %d residues outside them, %d with a disordered type' % (
        args.all_atom or args.pdb, len(types), len(ranges), '' if len(ranges) == 1 else 's', describe(domains),
        len(types) - len(folded), disordered))
    if args.reference:
        print(opep8.reference_summary(args.reference, positions, reference, domains))
    if restrained:
        print(opep8.restraint_summary(restrained, args.restrain_k))
    print('%d chain bonds, %d elastic bonds; platform %s; box %s, %s' % (
        len(bonds), len(pairs), simulation.context.getPlatform().getName(), opep8.box_text(args.box),
        'no fluid (Langevin)' if args.no_lb else '%s nodes' % opep8.grid_text(nodes)))
    if not args.no_lb:
        dx, dt, tau = force.getLatticeParametersInContext(simulation.context)
        print('Lattice: dx %g nm, dt %g ps, tau %.4f; fluid density %g kg/m^3; %s stencil; %s drag%s' % (
            dx.value_in_unit(unit.nanometer), dt.value_in_unit(unit.picosecond), tau, args.density, args.stencil,
            args.drag.lower(), ', fluctuating fluid' if args.fluid_fluctuations else ''))
    profile = None                                    # the steady profile u_x(z) of the flow
    if args.flow != 'none':
        mach = args.velocity/flow.sound_speed(args.spacing, args.dt)
        if args.flow == 'couette':
            profile = flow.couette_profile(args.velocity, nodes[2], args.spacing)
            print('Couette flow: faces at -/+ %g nm/ps along x (Mach %.4f), shear rate %.5f 1/ps, at rest at z = %g '
                  'nm' % (args.velocity, mach, flow.couette_shear_rate(args.velocity, nodes[2], args.spacing), rest))
        else:
            profile = flow.poiseuille_profile(acceleration, args.viscosity, nodes[2], args.spacing, tau)
            width = planes[1] - planes[0]
            print('Poiseuille flow: channel %g nm wide, walls at z = %g and %g nm; acceleration %.4e nm/ps^2; centre '
                  'line at z = %g nm, %g nm/ps (Mach %.4f); shear rate at the walls %.5f 1/ps' % (
                      width, *planes, acceleration, rest, profile(rest), mach, 4*args.velocity/width))
        start = rest + args.position
        print('The structure starts at z = %g nm, where the flow is %.5f nm/ps' % (start, profile(start)))
        if args.wall_potential != 'none':
            print('Wall potential %s of the %ss z = %g and %g nm: epsilon %g kJ/mol, sigma %g nm' % (
                args.wall_potential, 'face' if args.flow == 'couette' else 'wall', *planes, args.wall_epsilon,
                args.wall_sigma))

    check_inputs(args, system, integrator)
    checkpointFile = args.output + '.chk'
    if args.restart:
        # Positions, velocities, time, step count and random numbers come from the checkpoint; for a System
        # without LBMForce an OpenMM checkpoint is enough.
        if args.no_lb:
            simulation.loadCheckpoint(checkpointFile)
        else:
            openmmlbm.loadCheckpoint(checkpointFile, simulation.context, force)
        print('Restarted from %s at step %d' % (checkpointFile, simulation.currentStep))
    else:
        print('Energy (kJ/mol) of the chain bonds, elastic network, nonbonded terms: %.1f %.1f %.1f'
              % tuple(opep8.energies(simulation.context)))
        simulation.minimizeEnergy(tolerance=100*unit.kilojoule_per_mole/unit.nanometer, maxIterations=500000)
        print('After the minimization:                                               %.1f %.1f %.1f'
              % tuple(opep8.energies(simulation.context)))
        simulation.context.setVelocitiesToTemperature(args.temperature, args.seed)
        if profile is not None:
            # The particles start with the flow at their height, added to their thermal velocities, and the fluid
            # with the steady profile.
            state = simulation.context.getState(getPositions=True, getVelocities=True)
            z = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[:, 2]
            velocities = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)
            velocities[:, 0] += profile(np.mod(z, args.box[2]))
            simulation.context.setVelocities(velocities)
            flow.set_fluid_profile(force, simulation.context, profile, nodes, args.spacing, args.dt,
                                   solid_plane=args.flow == 'poiseuille')

    append = args.restart
    dcdFile = args.dcd or args.output + '.dcd'
    if args.restart:
        step = simulation.currentStep
        time = simulation.context.getTime().value_in_unit(unit.picosecond)
        truncate(args.output + '.log', step)
        truncate(args.output + '_temperature.txt', step)
        truncate(args.output + '_fluid_temperature.txt', step)
        truncate(args.output + '_com.txt', time)
        truncate(args.output + '_profile.txt', time)
        for k in range(len(ranges) if len(ranges) > 1 else 0):
            truncate('%s_com_%d.txt' % (args.output, k + 1), time)
        truncate_pvd(args.output + '.pvd', time)
        root, extension = os.path.splitext(dcdFile)
        dcdFile = '%s_%d%s' % (root, step, extension or '.dcd')
    simulation.reporters.append(app.StateDataReporter(sys.stdout, args.report, step=True, potentialEnergy=True,
                                                      temperature=True, speed=True))
    simulation.reporters.append(app.DCDReporter(dcdFile, args.report))
    simulation.reporters.append(app.StateDataReporter(args.output + '.log', args.report, step=True, time=True,
                                                      potentialEnergy=True, speed=True, separator='\t',
                                                      append=append))
    if args.no_lb:
        simulation.reporters.append(app.StateDataReporter(args.output + '_temperature.txt', args.report, step=True,
                                                          time=True, temperature=True, separator=' ', append=append))
    elif profile is not None:                         # relative to the flow, in place of LBMTemperatureReporter
        simulation.reporters.append(flow.FlowTemperatureReporter(args.output + '_temperature.txt', args.report, force,
                                                                 profile, args.box[2], append))
    else:
        temperatureFile = open(args.output + '_temperature.txt', 'a' if append else 'w')
        simulation.reporters.append(openmmlbm.LBMTemperatureReporter(temperatureFile, args.report, force))
    if profile is not None and args.profile > 0:
        simulation.reporters.append(flow.ProfileReporter(args.output + '_profile.txt', args.profile, force, nodes,
                                                         append))
    simulation.reporters.append(CentreOfMassReporter(args.output + '_com.txt', args.report, masses, append))
    if len(ranges) > 1:
        for k, (start, end) in enumerate(ranges):
            simulation.reporters.append(CentreOfMassReporter('%s_com_%d.txt' % (args.output, k + 1), args.report,
                                                             masses, append, start, end))
    if not args.no_lb and args.fluid_fluctuations:
        simulation.reporters.append(FluidTemperatureReporter(args.output + '_fluid_temperature.txt', 10*args.report,
                                                             force, args.spacing, append))
    if args.checkpoint > 0:
        if args.no_lb:
            simulation.reporters.append(app.CheckpointReporter(checkpointFile, args.checkpoint))
        else:
            simulation.reporters.append(openmmlbm.LBMCheckpointReporter(checkpointFile, args.checkpoint, force))
    if args.vtk > 0:
        simulation.reporters.append(openmmlbm.LBMVTKReporter(args.output, args.vtk, force, append=args.restart))
    simulation.step(max(0, args.steps - simulation.currentStep))

    simulation.saveState(args.output + '_final.xml')
    if not args.no_lb:
        np.savez(args.output + '_fluid.npz', state=np.array(force.getFluidState(simulation.context)),
                 time=simulation.context.getTime().value_in_unit(unit.picosecond))
    temperature = np.loadtxt(args.output + '_temperature.txt', ndmin=2)
    if len(temperature) > 0:
        print('Mean temperature of the particles%s over %d reports: %.1f K' % (
            ' relative to the flow' if profile is not None else '', len(temperature), temperature[:, 2].mean()))
    print('Files written with prefix', args.output)


if __name__ == '__main__':
    main()
