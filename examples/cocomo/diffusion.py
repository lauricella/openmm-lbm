# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""Diffusion of a protein, coarse grained with COCOMO2, in a lattice Boltzmann fluid.

Every bead is coupled to the fluid with the Euler-Maruyama scheme of LBMForce, which is also the
thermostat, with the explicit drag (the default) or the centred one (--drag Centered, docs/theory.md,
section 2).  With --fluid-fluctuations the fluid itself fluctuates at the same temperature (docs/theory.md,
section 7).  With --no-lb there is no fluid: OpenMM's LangevinMiddleIntegrator, at the same friction and
temperature, moves the beads without hydrodynamic interactions.  --stencil sets the interpolation stencil of the
coupling (docs/user_guide/interpolation.md; default NearestNode) and --density the density of the fluid (default
1000 kg/m^3); the lattice spacing, time step and relaxation time tau that the plugin uses are printed at the start.

Parameter sets (--preset):
  sod1       the folded protein SOD1 (110 beads, data/sod1.pdb), held folded by the elastic network of
             COCOMO2, with the nonbonded terms scaled by the solvent exposure of each residue
             (data/sod1.surface); box 15 nm, friction 10/ps, time step 10 fs, nu = 5.0175 nm^2/ps
             (five times the viscosity of water at 20 C, tau = 1.10), 200 ns
  sod1-g30   SOD1 in a box of 30 nm, friction 30/ps, 50 ns
  smoke      SOD1 with friction 5/ps for 2000 steps: a quick check that everything runs
  rlp        an intrinsically disordered protein (166 beads, data/rlp.pdb), no elastic network; box
             20 nm, friction 100/ps, time step 2 fs, nu = 1.0035 nm^2/ps (water at 20 C, tau = 0.52), 10 ns
All use a lattice spacing of 0.5 nm, water density, 298 K and the removal of the fluid momentum at
every step.  The box is cubic, --box L, or rectangular, --box LX LY LZ (nm); with the fluid each side must be a whole
number of lattice spacings, without it (--no-lb) any finite and positive sides.  A warning, which does not stop the
script, says when a chain of the starting structure may interact with its own periodic image (examples/README.md,
Rectangular boxes).  For a protein in water pass the viscosity of water at the temperature of the run, in nm^2/ps:
--viscosity 0.893 at 298 K, --viscosity 0.696 --temperature 310 at 310 K.

Another structure: --pdb, a coarse-grained PDB file with one bead per residue from any source (cocomo2.read_beads(),
which stops at an all-atom file), or --all-atom, an all-atom PDB file with a bead at the alpha carbon of every
residue (cocomo2.alpha_carbon_beads()), and --surface, the solvent accessible surface of each residue in nm^2
(cocomo2.py, surface.py), with --domain FIRST LAST for its folded domain (residues counted from 1: the exposure
scaling and, without --enm-domain, the elastic network); a structure without --domain is a disordered protein.  The
preset then gives only the parameters of the run (box, friction, viscosity, time step, steps), not its structure,
surface or domains.  A --pdb, --all-atom, --surface or --reference file that is not in the working directory is
looked for in data/.  --write-beads FILE writes the beads, centred in the box, to a PDB file that --pdb reads back,
with a REMARK that names the model; a file written by the OPEP8 example (its particles at the centres of the side
chains) is read as it is, with a warning.

Reference structure, the same in the four COCOMO2 scripts and in ../opep/main.py.  By default the elastic network of
the folded domains takes its distances from the starting structure, and the exposure scaling the surfaces of
--surface.  --reference FILE gives instead an all-atom structure of reference, for example the crystal structure of
the protein, when the starting positions come from elsewhere (a run of the OPEP8 model, a condensate): the beads are
placed in it at the alpha carbons, as with --all-atom, the elastic network takes its distances from it, and the
surface of every residue is computed from its atoms as surface.py computes it, each chain alone, the other chains
left out (cocomo2.read_reference(), cocomo2.residue_surfaces()).  --surface, if given, gives the surfaces instead,
for example those of a complex computed by surface.py with all its chains.  The reference must hold the residues of
the structure one by one: the same chains in the same order, with the same identifiers and lengths, the same amino
acids, and every residue with its heavy atoms, by name, and no others (cocomo2.check_reference()).  Otherwise the
script stops and says where.  It prints the RMSD of every domain of the elastic network between the
starting structure and the reference.  The starting positions, and the anchors of the restraints, still come from
--pdb or --all-atom.  A restart reads the reference again: give it the same options.

Several proteins.  The PDB file may hold several chains, for example several proteins or several copies of one, each
with its own identifier (segment identifier, columns 73-76, or chain identifier, column 22): consecutive beads with
the same identifier form a chain and are bonded, so two proteins that follow each other with the same identifier
would be joined.  Their folded domains are given by --domains FILE, a text file with one line per chain, in the
order of the chains in the PDB file: on each line the domains of that chain as pairs FIRST LAST separated by commas,
in residue numbers counted from 1 inside the chain (the position of the bead in its chain, not the residue number of
the PDB file), or "-" for a chain without folded domain; "#" starts a comment.  For three chains:

    1 108            # chain 1: one folded domain
    10 60, 70 150    # chain 2: two folded domains, each with its own elastic network
    -                # chain 3: disordered

The script converts them to the numbering of the whole structure (cocomo2.read_domains()) and checks that there is
one line per chain and that every domain lies inside its chain; a range given with --domain or --enm-domain must lie
inside one chain too.  The elastic network joins only beads of the same
domain: it holds each folded structure on its own and never joins two chains.  --domains sets the exposure scaling
and the elastic network; --enm-domains FILE, in the same format, gives other domains to the elastic network.  The
defaults of every preset and the rules of these options, the same in the four COCOMO2 scripts, are in
examples/README.md (Folded domains in the scripts).
--surface takes one file for the whole structure or one file per chain, in the order of the chains, with "-" in
place of the file of a chain without folded domain.  With more than
one chain the script also writes the centre of mass of every chain (<prefix>_com_<k>.txt below).

Restraints, the same in the four COCOMO2 scripts and in ../opep/main.py.  --restrain I [I ...] holds the beads I
(numbered from 1 in the whole structure) near their starting positions, those of the structure centred in the box,
with harmonic springs of constant --restrain-k (kJ/mol/nm^2, default 1000: about 0.05 nm along each axis at 310 K)
on the distance in the periodic box (cocomo2.restraint_force()); --restrain-file FILE adds the numbers written in a
file (separated by spaces or new lines, "#" starts a comment), for many beads.  A restrained bead stays coupled to
the fluid.  A restart takes the anchors again from the structure and the box: give it the same options.

The protocol: velocities at T, energy minimization, new velocities at
T, production.  Files written, with the prefix given by --output (default <preset>_lb_on, <preset>_lb_on_centered with
--drag Centered, <preset>_lb_on_fluct with --fluid-fluctuations, then _<stencil> in lower case with a stencil other
than NearestNode, or <preset>_lb_off):
  <prefix>.dcd               trajectory (DCD), every --report steps, written by OpenMM's DCDReporter: positions
                             in Angstrom, as in every DCD file, each molecule wrapped into the box as a whole
  <prefix>.log               step, time, potential energy, speed (OpenMM's StateDataReporter)
  <prefix>_temperature.txt   step, time (ps) and temperature of the beads, written by the plugin's
                             openmmlbm.LBMTemperatureReporter, which gives the right temperature for the drag scheme
                             (docs/theory.md, section 2); with --no-lb by OpenMM's StateDataReporter
  <prefix>_fluid_temperature.txt
                             with --fluid-fluctuations, the temperature of the fluid every 10 reports, from the
                             velocities of the nodes (FluidTemperatureReporter below): it shows that the fluid is
                             at the temperature of the run
  <prefix>_com.txt           time (ps) and centre of mass x y z (nm), not wrapped into the box: the
                             input of msd.py, which computes the diffusion coefficient
  <prefix>_com_<k>.txt       with more than one chain, the same for chain k = 1, 2, ... (the order of the PDB file)
  <prefix>_final.xml, <prefix>_fluid.npz   final state of the particles and of the fluid
  <prefix>.chk               checkpoint of the whole run, fluid included, every --checkpoint steps
  <prefix>_inputs.json       SHA-256 of the input files, of the System and of the integrator, written at the
                             start; a restart stops when they differ (check_inputs())
  <prefix>_density_<step>.vti, <prefix>_velocity_<step>.vti, <prefix>_particles_<step>.vtp, <prefix>.pvd
                             with --vtk N, every N steps, the fluid and the beads in VTK files for ParaView,
                             in OpenMM units (openmmlbm.LBMVTKReporter); open <prefix>.pvd for the series

A long run can be split into several jobs: if it stops (the time limit of a job, for example), run the same
command with --restart.  The run continues from the last checkpoint and stops at --steps, exactly as an
uninterrupted run would (docs/user_guide/restart.md).  The text files are cut at the step of the checkpoint
and continued, so that the reports written after the checkpoint by the interrupted job are not repeated, and so is
the collection of VTK files, <prefix>.pvd, whose files are written again; the trajectory continues in a new file, <prefix>_<step>.dcd, where <step> is the step of the checkpoint.  The restart
builds the System and the integrator again from the options and the files, and compares them, and the files, with
those recorded at the start in <prefix>_inputs.json: a structure, reference, surface, domain, restraint or time step
changed in between stops it, instead of continuing the run with another model.  The comparison is exact, without
tolerance: on another machine, or with another version of NumPy, the distances of the elastic network or the
surfaces that the script computes may differ in their last digits, and the restart stops; continue a run where it
started.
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
import openmmlbm
from openmmlbm import LBMForce

import cocomo2

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
STENCILS = ['NearestNode', 'Trilinear', 'ThreePoint', 'Keys']   # interpolation stencils of LBMForce
INPUT_FILES = ('pdb', 'all_atom', 'reference', 'surface', 'domains', 'enm_domains', 'restrain_file')   # check_inputs()

SOD1 = dict(pdb='sod1.pdb', surface='sod1.surface', domain=[1, 108], enm_domain=[2, 109], dt=0.01, viscosity=5.0175)
PRESETS = {
    'sod1': dict(SOD1, box=15.0, friction=10.0, steps=20000000, report=10000),
    'sod1-g30': dict(SOD1, box=30.0, friction=30.0, steps=5000000, report=10000),
    'smoke': dict(SOD1, box=15.0, friction=5.0, steps=2000, report=100),
    'rlp': dict(pdb='rlp.pdb', surface=None, domain=None, enm_domain=None, dt=0.002, viscosity=1.0035,
                box=20.0, friction=100.0, steps=5000000, report=5000),
}


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--preset', choices=sorted(PRESETS), default='sod1', help='parameter set (default sod1)')
    parser.add_argument('--no-lb', action='store_true', help='no fluid: LangevinMiddleIntegrator')
    parser.add_argument('--drag', choices=['Explicit', 'Centered'], default='Explicit',
                        help='drag scheme of LBMForce (default Explicit)')
    parser.add_argument('--fluid-fluctuations', action='store_true',
                        help='fluctuating fluid at the temperature of the beads (default off)')
    parser.add_argument('--stencil', choices=STENCILS, default='NearestNode',
                        help='interpolation stencil of the coupling (default NearestNode)')
    parser.add_argument('--density', type=float, default=1000.0, help='fluid density (kg/m^3, default 1000)')
    parser.add_argument('--box', type=float, nargs='+', metavar='L',
                        help='side of a cubic box, or the three sides LX LY LZ of a rectangular box (nm); with the '
                             'fluid each side must be a whole number of lattice spacings')
    parser.add_argument('--spacing', type=float, default=0.5, help='lattice spacing (nm, default 0.5)')
    parser.add_argument('--friction', type=float, help='friction (1/ps)')
    parser.add_argument('--viscosity', type=float, help='kinematic viscosity (nm^2/ps)')
    parser.add_argument('--temperature', type=float, default=298.0, help='temperature (K, default 298)')
    parser.add_argument('--dt', type=float, help='time step (ps)')
    parser.add_argument('--steps', type=int, help='number of production steps')
    parser.add_argument('--report', type=int, help='steps between reports')
    parser.add_argument('--seed', type=int, default=1234, help='random number seed (default 1234)')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--pdb', help='coarse-grained structure, one bead per residue (default from the preset, in '
                        'data/)')
    source.add_argument('--all-atom', metavar='PDB', help='all-atom structure, one bead per residue at the alpha carbon')
    parser.add_argument('--write-beads', metavar='PDB', help='write the beads, centred in the box, to this file')
    parser.add_argument('--surface', nargs='+', metavar='FILE',
                        help='solvent accessible surface of each residue in nm^2: one file, or one per chain in the '
                        'order of the chains, "-" for a chain without folded domain (default from the preset)')
    parser.add_argument('--reference', metavar='PDB',
                        help='all-atom reference structure of the folded domains: the elastic network and, without '
                        '--surface, the surfaces come from it, the starting positions from the structure (see above)')
    parser.add_argument('--domain', type=int, nargs=2, metavar=('FIRST', 'LAST'),
                        help='folded domain, residues counted from 1: the exposure scaling and, without --enm-domain, '
                        'the elastic network (sod1: 1 108)')
    parser.add_argument('--enm-domain', type=int, nargs=2, metavar=('FIRST', 'LAST'),
                        help='residues joined by the elastic network, when they differ from --domain (sod1: 2 109)')
    parser.add_argument('--domains', metavar='FILE',
                        help='folded domains of every chain, one line per chain (see above): the exposure scaling '
                        'and, without --enm-domains, the elastic network; instead of --domain')
    parser.add_argument('--enm-domains', metavar='FILE',
                        help='domains of the elastic network of every chain, in the format of --domains, when they '
                        'differ from --domains; instead of --enm-domain')
    parser.add_argument('--restrain', type=int, nargs='+', default=[], metavar='I',
                        help='beads held near their starting positions by harmonic restraints, numbered from 1 in '
                        'the whole structure (see above)')
    parser.add_argument('--restrain-file', metavar='FILE', help='file with more numbers of beads to restrain')
    parser.add_argument('--restrain-k', type=float, default=cocomo2.RESTRAINT_K,
                        help='force constant of the restraints (kJ/mol/nm^2, default %g)' % cocomo2.RESTRAINT_K)
    parser.add_argument('--platform', help='OpenMM platform (default: CUDA, then OpenCL, then Reference)')
    parser.add_argument('--precision', default='mixed', help='precision on CUDA, OpenCL and HIP (default mixed)')
    parser.add_argument('--output', help='prefix of the output files (default <preset>_lb_on, <preset>_lb_on_centered '
                        'with --drag Centered, then _fluct with --fluid-fluctuations, then _<stencil> with a stencil '
                        'other than NearestNode, or <preset>_lb_off)')
    parser.add_argument('--checkpoint', type=int,
                        help='steps between checkpoints in <prefix>.chk (default 100 reports, 0 = none)')
    parser.add_argument('--vtk', type=int, default=0,
                        help='steps between VTK files of the fluid and of the beads (default 0 = none)')
    parser.add_argument('--restart', action='store_true',
                        help='continue from <prefix>.chk, appending to the output files, up to --steps')
    args = parser.parse_args()
    if args.vtk > 0 and args.no_lb:
        parser.error('--vtk writes the fluid of LBMForce, so it cannot be used with --no-lb')
    if (args.domains or args.enm_domains) and (args.domain or args.enm_domain):
        parser.error('give the domains either as ranges (--domain, --enm-domain) or as files (--domains, '
                     '--enm-domains), not both')
    if args.domain is not None and args.enm_domain is None:
        args.enm_domain = args.domain          # one folded domain for both, instead of the ranges of the preset
    structure = args.pdb is not None or args.all_atom is not None   # another structure than that of the preset
    for key, value in PRESETS[args.preset].items():
        if key in ('pdb', 'domain', 'enm_domain', 'surface') and structure or key in ('domain', 'enm_domain') and (
                args.domains or args.enm_domains) or key == 'surface' and args.reference:
            continue                           # the surface and the ranges of the preset belong to its structure
        if getattr(args, key) is None:
            setattr(args, key, value)
    if isinstance(args.surface, str):
        args.surface = [args.surface]
    if args.pdb is not None and not os.path.exists(args.pdb):
        args.pdb = os.path.join(DATA, args.pdb)
    if args.all_atom is not None and not os.path.exists(args.all_atom):
        args.all_atom = os.path.join(DATA, args.all_atom)
    if args.reference is not None and not os.path.exists(args.reference):
        args.reference = os.path.join(DATA, args.reference)
    if args.surface:
        args.surface = [value if value == '-' or os.path.exists(value) else os.path.join(DATA, value)
                        for value in args.surface]
    if args.output is None:
        args.output = '%s_lb_%s' % (args.preset, 'off' if args.no_lb else 'on')
        if not args.no_lb and args.drag == 'Centered':
            args.output += '_centered'
        if not args.no_lb and args.fluid_fluctuations:
            args.output += '_fluct'
        if not args.no_lb and args.stencil != 'NearestNode':
            args.output += '_' + args.stencil.lower()
    try:
        args.box = cocomo2.box_sides(args.box)
        if not args.no_lb:
            cocomo2.lattice_nodes(args.box, args.spacing)
    except ValueError as error:
        parser.error(str(error))
    if args.checkpoint is None:
        args.checkpoint = 100*args.report
    return args


def lattice_summary(force, context, density, stencil):
    """One line with the lattice parameters that the plugin uses: spacing, time step, relaxation time tau (which
    must lie in [0.505, 2], docs/theory.md, section 6), the density of the fluid and the interpolation stencil."""
    dx, dt, tau = force.getLatticeParametersInContext(context)
    return 'Lattice: dx %g nm, dt %g ps, tau %.4f; fluid density %g kg/m^3; %s stencil' % (
        dx.value_in_unit(unit.nanometer), dt.value_in_unit(unit.picosecond), tau, density, stencil)


def select_platform(name, precision):
    """The named platform, or the fastest available one; the precision property on CUDA, OpenCL and HIP."""
    names = [name] if name else ['CUDA', 'OpenCL', 'Reference']
    for candidate in names:
        try:
            platform = mm.Platform.getPlatformByName(candidate)
        except mm.OpenMMException:
            if name:
                raise
            continue
        properties = {'Precision': precision} if candidate in ('CUDA', 'OpenCL', 'HIP') else {}
        return platform, properties


class CentreOfMassReporter:
    """Time and centre of mass of the particles start ... end - 1 (default all), from positions that are not
    wrapped into the box."""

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
    """Temperature of a fluctuating fluid, from the velocities of its nodes (LBMForce.getFluidFields).

    At equilibrium the fluid of each cell, of mass m = rho dx^3, moves with the velocity u of its node, and every
    component of its momentum carries kB T/2 (docs/theory.md, section 7): T = <m (u - <u>)^2>/kB, averaged over the
    fluid nodes and the three components, with the mean velocity of the fluid subtracted.  Without fluid
    fluctuations the fluid is not thermal and this temperature stays near zero.  Reading the fields of the whole lattice
    takes time (0.7 s for 60^3 nodes), so the script reports it every 10 reports.
    """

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
        fluid = rho > 0                   # solid nodes have zero density
        du = u[fluid] - u[fluid].mean(axis=0)
        kB = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
        temperature = (rho[fluid, None]*self._cellVolume*du**2).mean()/kB     # Da nm^2/ps^2 = kJ/mol
        print('%d %.2f' % (simulation.currentStep, temperature), file=self._out, flush=True)


def describe(domains):
    """The domains as text, in the numbering of the whole structure."""
    return ', '.join('%d-%d' % domain for domain in domains) if domains else 'none'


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
    args = parse_arguments()
    if args.all_atom:
        names, chains, positions = cocomo2.alpha_carbon_beads(args.all_atom)
    else:
        names, chains, positions = cocomo2.read_beads(args.pdb)
    ranges = cocomo2.chain_ranges(chains)
    positions = cocomo2.centred(positions, args.box)
    for warning in cocomo2.periodic_image_warnings(positions, chains, args.box, cocomo2.CUTOFF):
        print('Warning: %s' % warning, file=sys.stderr)
    if args.write_beads:
        cocomo2.write_beads(args.write_beads, names, chains, positions, args.box)
    exposed, network = cocomo2.folded_domains(chains, args.domain, args.enm_domain, args.domains, args.enm_domains)
    if exposed and not args.surface and not args.reference:
        raise ValueError('folded domains need the surface of every residue (--surface or --reference)')
    if args.reference:                  # the geometry of the elastic network, and the surfaces without --surface
        reference, residues = cocomo2.read_reference(args.reference, names, chains, exposed + network)
    else:
        reference = positions
    if not exposed:
        surfaces = None
    elif args.surface:
        surfaces = cocomo2.read_surfaces(args.surface, chains)
    else:
        surfaces = cocomo2.residue_surfaces(residues, exposed)
    xi = cocomo2.exposure(names, surfaces, exposed) if exposed else None
    pairs = cocomo2.elastic_network(reference, network)
    restrained = cocomo2.restrained_particles(args.restrain, args.restrain_file, len(names))
    system = cocomo2.create_system(names, chains, args.box, xi, pairs, restrained=restrained, positions=positions,
                                   restraint_k=args.restrain_k)
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]

    if args.no_lb:
        integrator = mm.LangevinMiddleIntegrator(args.temperature, args.friction, args.dt)
        integrator.setRandomNumberSeed(args.seed)
    else:
        force = LBMForce()
        force.setGridSize(*cocomo2.lattice_nodes(args.box, args.spacing))
        force.setFluidDensity((args.density*unit.kilogram/unit.meter**3*unit.AVOGADRO_CONSTANT_NA).value_in_unit(
            unit.dalton/unit.nanometer**3))
        force.setKinematicViscosity(args.viscosity)
        force.setFriction(args.friction)
        force.setTemperature(args.temperature)
        force.setRandomNumberSeed(args.seed)
        force.setFluidMomentumRemovalFrequency(1)
        force.setDragScheme(getattr(LBMForce, args.drag))
        force.setInterpolationStencil(getattr(LBMForce, args.stencil))
        force.setFluidFluctuations(args.fluid_fluctuations)
        for i in range(system.getNumParticles()):
            force.addParticle(i)
        system.addForce(force)          # the last force of the System, as the centred drag requires
        integrator = mm.VerletIntegrator(args.dt)

    topology = app.Topology()
    topology.setPeriodicBoxVectors(cocomo2.box_vectors(args.box))
    chain = None
    for i, name in enumerate(names):
        if i == 0 or chains[i] != chains[i - 1]:
            chain = topology.addChain(chains[i])
        topology.addAtom('CA', app.element.carbon, topology.addResidue(name, chain))
    platform, properties = select_platform(args.platform, args.precision)
    simulation = app.Simulation(topology, system, integrator, platform, properties)
    simulation.context.setPositions(positions)

    print('Structure %s: %d beads in %d chain%s; folded domains %s; elastic network %s' % (
        args.all_atom or args.pdb, len(names), len(ranges), '' if len(ranges) == 1 else 's', describe(exposed),
        describe(network)))
    if args.reference:
        print(cocomo2.reference_summary(args.reference, positions, reference, network, exposed, args.surface))
    if restrained:
        print(cocomo2.restraint_summary(restrained, args.restrain_k))
    print('Platform %s; %d beads, %d elastic bonds, box %s, %s' % (
        platform.getName(), len(names), len(pairs), cocomo2.box_text(args.box),
        'no fluid (Langevin)' if args.no_lb else '%s lattice nodes' % cocomo2.grid_text(
            cocomo2.lattice_nodes(args.box, args.spacing))))
    print('Friction %g 1/ps, viscosity %g nm^2/ps, %g K, dt %g ps, %d steps (%g ns)%s' % (
        args.friction, args.viscosity, args.temperature, args.dt, args.steps, args.steps*args.dt/1000,
        '' if args.no_lb else ', %s drag%s' % (args.drag.lower(), ', fluctuating fluid' if args.fluid_fluctuations
                                               else '')))
    if not args.no_lb:
        print(lattice_summary(force, simulation.context, args.density, args.stencil))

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
        simulation.context.setVelocitiesToTemperature(args.temperature, args.seed)
        simulation.minimizeEnergy(tolerance=100*unit.kilojoule_per_mole/unit.nanometer, maxIterations=500000)
        energy = simulation.context.getState(getEnergy=True).getPotentialEnergy()
        print('Potential energy after minimization: %.1f kJ/mol' % energy.value_in_unit(unit.kilojoule_per_mole))
        simulation.context.setVelocitiesToTemperature(args.temperature, args.seed + 1)

    append = args.restart
    dcdFile = args.output + '.dcd'
    if args.restart:
        step = simulation.currentStep
        time = simulation.context.getTime().value_in_unit(unit.picosecond)
        truncate(args.output + '.log', step)
        truncate(args.output + '_temperature.txt', step)
        truncate(args.output + '_fluid_temperature.txt', step)
        truncate(args.output + '_com.txt', time)
        for k in range(len(ranges) if len(ranges) > 1 else 0):
            truncate('%s_com_%d.txt' % (args.output, k + 1), time)
        truncate_pvd(args.output + '.pvd', time)
        dcdFile = '%s_%d.dcd' % (args.output, step)
    simulation.reporters.append(app.DCDReporter(dcdFile, args.report))
    simulation.reporters.append(app.StateDataReporter(args.output + '.log', args.report, step=True, time=True,
                                                      potentialEnergy=True, speed=True,
                                                      separator='\t', append=append))
    if args.no_lb:
        simulation.reporters.append(app.StateDataReporter(args.output + '_temperature.txt', args.report, step=True,
                                                          time=True, temperature=True, separator=' ', append=append))
    else:
        temperatureFile = open(args.output + '_temperature.txt', 'a' if append else 'w')
        simulation.reporters.append(openmmlbm.LBMTemperatureReporter(temperatureFile, args.report, force))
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
    print('Mean temperature of the beads over %d reports: %.1f K' % (len(temperature), temperature[:, 2].mean()))
    if not args.no_lb and args.fluid_fluctuations:
        fluid = np.loadtxt(args.output + '_fluid_temperature.txt', ndmin=2)
        if len(fluid) > 0:
            print('Mean temperature of the fluid over %d values: %.1f K' % (len(fluid), fluid[:, 1].mean()))
    print('Files written with prefix', args.output)


if __name__ == '__main__':
    main()
