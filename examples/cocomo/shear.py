# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""A protein in the middle of a double Couette flow: two open faces that move in opposite directions.

The box is open along z: the face z = 0 (ZMin) moves with -v along x and the face z = L_z (ZMax) with +v, both
DensityVelocity faces at the density of the fluid (docs/user_guide/api_reference.md, Open faces); x and y stay
periodic.  The velocity of a face holds one node beyond it, so the fluid is sheared at the rate
gamma_dot = 2 v/((n_z + 1) dx) and its velocity is zero at z0 = (n_z - 1) dx/2, half a spacing below the middle of the
box, where the protein starts.  There the protein turns about y with the vorticity of the flow, and it is carried
along x only when it diffuses away from the middle.  A sphere would turn at gamma_dot/2; a body of another shape turns
faster or slower as its orientation changes (the Jeffery orbits of an ellipsoid), so its rate differs from gamma_dot/2
and changes along the run.  The protein is, by default, the SOD1 of diffusion.py (COCOMO2, 110 beads, data/sod1.pdb,
the same exposure and elastic network; other structures below).  Nothing keeps it in the middle: make the box high
enough that it does not reach the faces during the run (with D of about 15 A^2/ns it moves by about 5 nm in 100 ns).
The beads still live in the periodic box of OpenMM, and a bead that crossed a face would be coupled to the fluid next
to the opposite face, which moves the other way: the faces neither reflect the beads nor push them back.
--wall-potential wca or hertz adds a repulsive potential of the two faces on every bead, which keeps the protein
inside:

    wca     U(d) = 4 epsilon ((sigma/d)^12 - (sigma/d)^6) + epsilon for d < 2^(1/6) sigma, 0 beyond: impenetrable
    hertz   U(d) = epsilon max(0, 1 - d/sigma)^(5/2): soft, at most epsilon, so a bead pushed hard can still cross

with d the distance of the bead from the face, z + dx/2 from ZMin and (n_z - 1/2) dx - z from ZMax
(wall_potential() below, an OpenMM CustomExternalForce).  The force is along z only, so along the faces the
protein slides freely and only the fluid drags it.

The fluid starts with the linear profile of the Couette flow (setFluidState()), so that the protein does not wait for
the flow to build up.  By default the fluid fluctuates at the temperature of the run and the drag is centred, so
that the protein diffuses with its hydrodynamic mobility (docs/theory.md, sections 2 and 7); --no-fluid-fluctuations
and --drag Explicit give the default coupling of diffusion.py.  The viscosity is given in physical units
(--viscosity, nm^2/ps, water at 298 K by default); the plugin converts it to the relaxation time tau of the lattice,
which the script prints.

The speed of the faces must stay well below the speed of sound of the lattice, c_s = dx/(sqrt(3) dt), 28.9 nm/ps
with the default lattice: the script refuses faces faster than Mach 0.1, 2.9 nm/ps.  Keep them at 1 nm/ps or below
(Mach 0.035): the thermal fluctuations of the fluid add to the flow a velocity of standard deviation
sqrt(k_B T/(rho dx^3)) per node and component, 0.18 nm/ps at 298 K, and the largest of them on the lattice reach
about five times that.  The shear rates of these runs are those of molecular dynamics: with v = 0.5 nm/ps and a
height of 50 nm, gamma_dot = 0.02/ps = 2e10/s, and with a rotation time of SOD1 in water of about 7 ns the
Weissenberg number gamma_dot*tau_r is about 140; a Weissenberg number of 1 needs v of about 0.004 nm/ps, well below
the thermal velocity of the fluid.

Another structure, or several proteins.  --pdb gives a coarse-grained PDB file with one bead per residue and
--surface the solvent accessible surface of each residue (surface.py); without a domain option a structure other
than the default is a disordered protein.  The file may hold several chains (several proteins, or several copies of
one), each with its own identifier (segment identifier, columns 73-76, or chain identifier, column 22): consecutive
beads with the same identifier form one chain and are bonded.  Their folded domains are given by --domains FILE, one
line per chain in the order of the PDB file, with the domains of the chain as pairs FIRST LAST separated by commas,
in residue numbers counted from 1 inside the chain, or "-" for a chain without folded domain ("#" starts a comment):

    1 108            # chain 1
    10 60, 70 150    # chain 2: two folded domains
    -                # chain 3: disordered

The script converts them to the numbering of the whole structure (cocomo2.read_domains()) and checks them.  The
elastic network joins only beads of the same domain: it holds each folded structure on its own and never joins two
chains.  --enm-domains FILE gives other domains to the elastic network; --surface takes one file or one per chain,
with "-" in place of the file of a chain without folded domain.
The structure is centred as a whole on the plane at rest, and with several chains the motion of every chain is
written to its own file (<prefix>_motion_<k>.txt below).

How to run it.  Activate the environment where OpenMM and openmm-lbm are installed, go to a working directory, where
the output files are written, and give Python the path of the script in the repository: the script reads
cocomo2.py, data/ and ../fluid/initial_state.py next to itself, so keep it there instead of copying it alone.  Below,
shear.py stands for /path/to/openmm-lbm/examples/cocomo/shear.py.

  python shear.py                                                      # the defaults: SOD1 in water at 298 K,
                                                                       # faces at -/+0.5 nm/ps, 10 ns
  python shear.py --velocity 1 --steps 5000000 --output v1             # faster faces, 50 ns, files v1*
  python shear.py --box 40 40 --height 80                              # a larger box
  python shear.py --vtk 10000                                          # VTK files for ParaView every 100 ps
  python shear.py --wall-potential wca                                 # faces that push the beads back
  python shear.py --pdb two.pdb --surface a.surface b.surface --domains two.domains   # two proteins
  python shear.py --restart                                            # continue a stopped run from shear.chk
  python shear.py --temperature 0 --no-fluid-fluctuations --drag Explicit --steps 100000
                                                                       # 1 ns without noise: the deterministic flow
  python shear.py --platform Reference --box 10 10 --height 12 --steps 1000    # a quick try on a CPU (20 s)

Options (python shear.py --help lists them with their defaults):
  flow        --velocity V (nm/ps, default 0.5: ZMin moves with -V, ZMax with +V along x; at most 0.1 c_s, better
              at most 1), --height LZ (nm, default 50), --box LX LY (nm, default 30 30); every side a whole number
              of lattice spacings
  fluid       --viscosity (nm^2/ps, default 0.893, water at 298 K), --temperature (K, default 298; 0 = no noise),
              --no-fluid-fluctuations (a fluid without thermal fluctuations), --spacing (nm, default 0.5),
              --dt (ps, default 0.01)
  coupling    --friction (1/ps, default 30), --drag Centered|Explicit (default Centered)
  faces       --wall-potential none|wca|hertz (default none: the faces do not act on the beads), --wall-epsilon
              (kJ/mol, default 2.5 for wca, about k_B T at 300 K, and 125 for hertz, about 50 k_B T), --wall-sigma
              (nm, default 0.5)
  structure   --pdb FILE (default data/sod1.pdb) or --all-atom FILE (an all-atom file, one bead per residue at the
              alpha carbon), --surface FILE [FILE ...] (one file, or one per chain, "-" for a
              chain without folded domain; default data/sod1.surface), --domain FIRST LAST and --enm-domain FIRST
              LAST (one folded domain of the whole structure for the exposure scaling and the elastic network;
              default 1 108 and 2 109 for SOD1; --domain alone sets both, --enm-domain alone keeps the exposure
              1 108 of SOD1), or --domains FILE and --enm-domains FILE (the domains of every chain, one line per
              chain; see above); the rules, the same in the four COCOMO2 scripts, are in examples/README.md
              (Folded domains in the scripts)
  reference   --reference FILE (an all-atom structure of reference: the elastic network of the folded domains and,
              without --surface, their surfaces come from it, the starting positions from the structure): see
              diffusion.py --help
  restraints  --restrain I [I ...] and --restrain-file FILE (beads numbered from 1 in the whole structure, held
              near their starting positions), --restrain-k (kJ/mol/nm^2, default 1000): see diffusion.py --help
  run         --steps (default 1000000, 10 ns), --seed, --platform CUDA|OpenCL|HIP|Reference (default the fastest
              available), --precision single|mixed|double (default mixed)
  output      --output PREFIX (default shear), --report N (steps between reports, default 1000: 10 ps),
              --profile N (steps between profiles of the fluid, default 10000: 100 ps; 0 = none), --vtk N (steps
              between VTK files, default 0 = none), --checkpoint N (steps between checkpoints, a multiple of --report;
              default 100 reports, 0 = none), --restart

Files written, with the prefix given by --output (default shear):
  <prefix>.dcd               trajectory, every --report steps (OpenMM's DCDReporter: positions in Angstrom)
  <prefix>.log               step, time, potential energy, speed
  <prefix>_temperature.txt   temperature of the beads, from openmmlbm.LBMTemperatureReporter; it includes the
                             velocity of the flow at the beads, a few tenths of a percent at the default shear
  <prefix>_motion.txt        every --report steps: time (ps); centre of mass x y z (nm, not wrapped into the box);
                             velocity of the imposed flow at the height of the centre of mass (nm/ps); rotation of
                             the protein from its starting structure as a quaternion w x y z (best fit weighted by
                             the masses); angle of rotation about y accumulated since the start (rad, the sum of
                             the rotations about y between two reports, written with all its digits so that a
                             restarted run continues it exactly)
  <prefix>_motion_<k>.txt    with several chains, the same for chain k = 1, 2, ... (the order of the PDB file),
                             instead of <prefix>_motion.txt
  <prefix>_profile.txt       every --profile steps: time (ps) and the mean velocity u_x of the fluid on each
                             plane of nodes k = 0 ... n_z - 1 (nm/ps), averaged over x and y
  <prefix>.chk               checkpoint of the whole run, fluid included, every --checkpoint steps; the same
                             command with --restart continues the run up to --steps (docs/user_guide/restart.md)
  <prefix>_inputs.json       SHA-256 of the input files, of the System and of the integrator, written at the
                             start; a restart stops when they differ (check_inputs())
  <prefix>_density_<step>.vti, <prefix>_velocity_<step>.vti, <prefix>_particles_<step>.vtp, <prefix>.pvd
                             with --vtk N, every N steps, the fluid (density and velocity on the nodes) and the
                             beads (positions, velocities, masses) in VTK files for ParaView, in OpenMM units
                             (openmmlbm.LBMVTKReporter); open <prefix>.pvd for the series.  The velocity of the
                             fluid is the whole velocity, the Couette flow and the thermal fluctuations; with the
                             default box a pair of files of the fluid takes about 6 MB
"""

import argparse
import hashlib
import json
import math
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

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
sys.path.insert(0, os.path.join(HERE, '..', 'fluid'))
from initial_state import equilibrium_deviation          # noqa: E402

DENSITY = 1000.0                   # kg/m^3, water: the default of --density
STENCILS = ['NearestNode', 'Trilinear', 'ThreePoint', 'Keys']   # interpolation stencils of LBMForce
INPUT_FILES = ('pdb', 'all_atom', 'reference', 'surface', 'domains', 'enm_domains', 'restrain_file')   # check_inputs()


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--velocity', type=float, default=0.5,
                        help='speed of the faces along x in nm/ps: ZMin moves with -v, ZMax with +v (default 0.5)')
    parser.add_argument('--box', type=float, nargs=2, default=[30.0, 30.0], metavar=('LX', 'LY'),
                        help='sides of the box along x and y in nm (default 30 30)')
    parser.add_argument('--height', type=float, default=50.0, help='side of the box along z in nm (default 50)')
    parser.add_argument('--spacing', type=float, default=0.5, help='lattice spacing in nm (default 0.5)')
    parser.add_argument('--dt', type=float, default=0.01, help='time step in ps (default 0.01)')
    parser.add_argument('--viscosity', type=float, default=0.893,
                        help='kinematic viscosity in nm^2/ps (default 0.893, water at 298 K)')
    parser.add_argument('--temperature', type=float, default=298.0, help='temperature in K (default 298)')
    parser.add_argument('--friction', type=float, default=30.0, help='friction in 1/ps (default 30)')
    parser.add_argument('--drag', choices=['Explicit', 'Centered'], default='Centered',
                        help='drag scheme of LBMForce (default Centered)')
    parser.add_argument('--stencil', choices=STENCILS, default='NearestNode',
                        help='interpolation stencil of the coupling (default NearestNode)')
    parser.add_argument('--density', type=float, default=DENSITY, help='fluid density in kg/m^3 (default 1000)')
    parser.add_argument('--no-fluid-fluctuations', action='store_true',
                        help='a fluid without thermal fluctuations (the default fluctuates at --temperature)')
    parser.add_argument('--wall-potential', choices=['none', 'wca', 'hertz'], default='none',
                        help='repulsive potential of the faces on the beads (default none)')
    parser.add_argument('--wall-epsilon', type=float,
                        help='strength of the wall potential in kJ/mol (default 2.5 for wca, 125 for hertz)')
    parser.add_argument('--wall-sigma', type=float, default=0.5, help='range of the wall potential in nm (default 0.5)')
    parser.add_argument('--steps', type=int, default=1000000, help='number of steps (default 1000000: 10 ns)')
    parser.add_argument('--report', type=int, default=1000, help='steps between reports (default 1000)')
    parser.add_argument('--profile', type=int, default=10000,
                        help='steps between profiles of the fluid (default 10000: 100 ps; 0 = none)')
    parser.add_argument('--seed', type=int, default=1234, help='random number seed (default 1234)')
    add_structure_arguments(parser)
    parser.add_argument('--platform', help='OpenMM platform (default: CUDA, then OpenCL, then Reference)')
    parser.add_argument('--precision', default='mixed', help='precision on CUDA, OpenCL and HIP (default mixed)')
    parser.add_argument('--output', default='shear', help='prefix of the output files (default shear)')
    parser.add_argument('--checkpoint', type=int, help='steps between checkpoints (default 100 reports, 0 = none)')
    parser.add_argument('--vtk', type=int, default=0,
                        help='steps between VTK files of the fluid and of the beads, for ParaView (default 0 = none)')
    parser.add_argument('--restart', action='store_true',
                        help='continue from <prefix>.chk, appending to the output files, up to --steps')
    args = parser.parse_args()
    check_structure_arguments(parser, args)
    cs = args.spacing/(math.sqrt(3)*args.dt)
    if abs(args.velocity) > 0.1*cs:
        parser.error('the faces move at Mach %.3f of the lattice: keep |--velocity| below 0.1 c_s = %.3f nm/ps'
                     % (abs(args.velocity)/cs, 0.1*cs))
    for side in args.box + [args.height]:
        if abs(round(side/args.spacing)*args.spacing - side) > 1e-9*side:
            parser.error('every side of the box must be a whole number of lattice spacings')
    if args.checkpoint is None:
        args.checkpoint = 100*args.report
    if args.checkpoint % args.report != 0:
        parser.error('--checkpoint must be a multiple of --report, so that a restart continues the reports exactly')
    check_wall_arguments(parser, args)
    return args


def add_structure_arguments(parser):
    """The options of the structure: the PDB file, the surface of the residues, the folded domains and the
    restraints."""
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--pdb', help='coarse-grained structure, one bead per residue (default data/sod1.pdb)')
    source.add_argument('--all-atom', metavar='PDB', help='all-atom structure, one bead per residue at the alpha carbon')
    parser.add_argument('--surface', nargs='+', metavar='FILE',
                        help='solvent accessible surface of each residue in nm^2: one file, or one per chain in the '
                        'order of the chains, "-" for a chain without folded domain (default data/sod1.surface with '
                        'the default structure)')
    parser.add_argument('--reference', metavar='PDB',
                        help='all-atom reference structure of the folded domains: the elastic network and, without '
                        '--surface, the surfaces come from it, the starting positions from the structure (as in '
                        'diffusion.py)')
    parser.add_argument('--domain', type=int, nargs=2, metavar=('FIRST', 'LAST'),
                        help='folded domain, residues counted from 1: the exposure scaling and, without --enm-domain, '
                        'the elastic network (SOD1: 1 108)')
    parser.add_argument('--enm-domain', type=int, nargs=2, metavar=('FIRST', 'LAST'),
                        help='residues joined by the elastic network, when they differ from --domain (SOD1: 2 109)')
    parser.add_argument('--domains', metavar='FILE',
                        help='folded domains of every chain, one line per chain: the exposure scaling and, without '
                        '--enm-domains, the elastic network; instead of --domain')
    parser.add_argument('--enm-domains', metavar='FILE',
                        help='domains of the elastic network of every chain, in the format of --domains, when they '
                        'differ from it; instead of --enm-domain')
    parser.add_argument('--restrain', type=int, nargs='+', default=[], metavar='I',
                        help='beads held near their starting positions by harmonic restraints, numbered from 1 in '
                        'the whole structure (as in diffusion.py)')
    parser.add_argument('--restrain-file', metavar='FILE', help='file with more numbers of beads to restrain')
    parser.add_argument('--restrain-k', type=float, default=cocomo2.RESTRAINT_K,
                        help='force constant of the restraints (kJ/mol/nm^2, default %g)' % cocomo2.RESTRAINT_K)


def check_structure_arguments(parser, args):
    """The default structure, SOD1 with its two ranges, and the checks of the options of the structure."""
    if (args.domains or args.enm_domains) and (args.domain or args.enm_domain):
        parser.error('give the domains either as ranges (--domain, --enm-domain) or as files (--domains, '
                     '--enm-domains), not both')
    if args.domain is not None and args.enm_domain is None:
        args.enm_domain = args.domain                 # one folded domain for both
    if args.pdb is None and args.all_atom is None:
        args.pdb = os.path.join(DATA, 'sod1.pdb')
        if args.surface is None and args.reference is None:
            args.surface = [os.path.join(DATA, 'sod1.surface')]
        if not (args.domains or args.enm_domains):    # the ranges of SOD1 for those that are not given
            if args.domain is None:
                args.domain = [1, 108]
            if args.enm_domain is None:
                args.enm_domain = [2, 109]
    if (args.domain or args.domains) and not args.surface and not args.reference:
        parser.error('folded domains need the surface of every residue (--surface or --reference)')


def build_structure(args):
    """Names, chains, positions (nm), the chains as bead ranges, the scaling factors xi and the pairs of the
    elastic network of the structure of the options, with the reference structure of --reference if given."""
    if args.all_atom:
        names, chains, positions = cocomo2.alpha_carbon_beads(args.all_atom)
    else:
        names, chains, positions = cocomo2.read_beads(args.pdb)
    exposed, network = cocomo2.folded_domains(chains, args.domain, args.enm_domain, args.domains, args.enm_domains)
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
    print('Structure %s: %d beads in %d chain(s); folded domains %s; elastic network %s' % (
        args.all_atom or args.pdb, len(names), len(cocomo2.chain_ranges(chains)),
        ', '.join('%d-%d' % d for d in exposed) or 'none', ', '.join('%d-%d' % d for d in network) or 'none'))
    if args.reference:
        print(cocomo2.reference_summary(args.reference, positions, reference, network, exposed, args.surface))
    return names, chains, positions, cocomo2.chain_ranges(chains), xi, pairs


def motion_files(prefix, ranges):
    """The files of the motion: <prefix>_motion.txt for one chain, <prefix>_motion_<k>.txt for chain k = 1, 2, ...
    with several; with the bead range of each."""
    if len(ranges) == 1:
        return [(prefix + '_motion.txt',) + tuple(ranges[0])]
    return [('%s_motion_%d.txt' % (prefix, k + 1), start, end) for k, (start, end) in enumerate(ranges)]


def check_wall_arguments(parser, args):
    """The default strength of the wall potential, and positive values."""
    if args.wall_epsilon is None:
        args.wall_epsilon = 125.0 if args.wall_potential == 'hertz' else 2.5
    if args.wall_epsilon <= 0 or args.wall_sigma <= 0:
        parser.error('--wall-epsilon and --wall-sigma must be positive')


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


def best_rotation(reference, current, weights):
    """The rotation matrix R that brings the centred reference positions onto the centred current ones, R r ~ x,
    weighted by the masses (Kabsch)."""
    a = (weights[:, None]*current).T @ reference
    u, s, vt = np.linalg.svd(a)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def quaternion(r):
    """Unit quaternion (w, x, y, z) of a rotation matrix, with w >= 0."""
    w = math.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2]))/2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2]))/2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2]))/2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2]))/2, r[1, 0] - r[0, 1])
    q = np.array([w, x, y, z])
    return q/np.linalg.norm(q)


def rotation_vector(r):
    """Axis times angle of a rotation matrix (the angle in [0, pi])."""
    angle = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1)/2)))
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])/(2*math.sin(angle))
    return angle*axis


class MotionReporter:
    """Centre of mass, rotation from the starting structure and angle of rotation about y accumulated, of the beads
    start ... end - 1 (default all: one chain of a structure with several)."""

    def __init__(self, file, interval, weights, reference, flow, append=False, positions=None, start=0, end=None):
        """weights are the masses or the mass fractions of all the beads.  With append, the run continues from a
        checkpoint: the accumulated angle is read from the last line of the file and the orientation is computed from
        the positions of the checkpoint, as the uninterrupted run did at that report."""
        self._interval = interval
        self._slice = slice(start, end)
        self._weights = np.asarray(weights, dtype=float)[self._slice]
        self._weights = self._weights/self._weights.sum()
        reference = np.asarray(reference)[self._slice]
        self._reference = reference - self._weights @ reference
        self._flow = flow
        self._previous = np.eye(3)
        self._angle = 0.0
        if append and os.path.exists(file):
            last = [line for line in open(file) if line.strip() and not line.startswith('#')]
            if last:
                self._angle = float(last[-1].split()[9])
                positions = np.asarray(positions)[self._slice]
                self._previous = best_rotation(self._reference, positions - self._weights @ positions, self._weights)
        self._out = open(file, 'a' if append else 'w')
        if not append:
            print('# time (ps), centre of mass x y z (nm), flow velocity at its height (nm/ps), rotation from the '
                  'start as quaternion w x y z, angle of rotation about y accumulated (rad)', file=self._out)

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return {'steps': steps, 'periodic': False, 'include': ['positions']}

    def report(self, simulation, state):
        x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[self._slice]
        com = self._weights @ x
        r = best_rotation(self._reference, x - com, self._weights)
        self._angle += float(rotation_vector(r @ self._previous.T)[1])
        self._previous = r
        print('%.3f %.6f %.6f %.6f %.6f %.8f %.8f %.8f %.8f %r' % (
            state.getTime().value_in_unit(unit.picosecond), *com, self._flow(com[2]), *quaternion(r), self._angle),
            file=self._out, flush=True)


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


def truncate_pvd(file, lastTime):
    """Remove from a ParaView collection the files written after lastTime (ps), which a restarted run writes again."""
    if not os.path.exists(file):
        return
    with open(file) as lines:
        kept = [line for line in lines if '<DataSet ' not in line or
                float(line.split('timestep="')[1].split('"')[0]) <= lastTime + 1e-6]
    with open(file, 'w') as out:
        out.writelines(kept)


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


def main():
    args = parse_arguments()
    dx = args.spacing
    nodes = [round(args.box[0]/dx), round(args.box[1]/dx), round(args.height/dx)]
    box = np.array([nodes[0]*dx, nodes[1]*dx, nodes[2]*dx])
    names, chains, positions, ranges, xi, pairs = build_structure(args)
    # The structure starts where the flow is at rest: z0 = (n_z - 1) dx/2, half a spacing below the middle of the
    # box, since the plates are at -dx and n_z dx.
    positions = cocomo2.centred(positions, box)
    positions[:, 2] += 0.5*(nodes[2] - 1)*dx - 0.5*box[2]
    restrained = cocomo2.restrained_particles(args.restrain, args.restrain_file, len(names))
    system = cocomo2.create_system(names, chains, float(box.min()), xi, pairs, restrained=restrained,
                                   positions=positions, restraint_k=args.restrain_k)
    if restrained:
        print(cocomo2.restraint_summary(restrained, args.restrain_k))
    system.setDefaultPeriodicBoxVectors(mm.Vec3(box[0], 0, 0), mm.Vec3(0, box[1], 0), mm.Vec3(0, 0, box[2]))
    masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])
    weights = masses/masses.sum()
    if args.wall_potential != 'none':                 # before the LBMForce, which must be the last force
        wall = wall_potential(args.wall_potential, args.wall_epsilon, args.wall_sigma, -0.5*dx,
                              (nodes[2] - 0.5)*dx, box[2])
        for i in range(system.getNumParticles()):
            wall.addParticle(i, [])
        system.addForce(wall)

    v = args.velocity
    def flow(z):
        """The imposed Couette profile: -v at z = -dx, +v at z = n_z dx."""
        return -v + 2*v*(z + dx)/((nodes[2] + 1)*dx)

    fluctuations = not args.no_fluid_fluctuations and args.temperature > 0
    force = LBMForce()
    force.setGridSize(*nodes)
    force.setFluidDensity((args.density*unit.kilogram/unit.meter**3*unit.AVOGADRO_CONSTANT_NA).value_in_unit(
        unit.dalton/unit.nanometer**3))
    force.setKinematicViscosity(args.viscosity)
    force.setFriction(args.friction)
    force.setTemperature(args.temperature)
    force.setRandomNumberSeed(args.seed)
    force.setFluidFluctuations(fluctuations)
    force.setDragScheme(getattr(LBMForce, args.drag))
    force.setInterpolationStencil(getattr(LBMForce, args.stencil))
    force.setFluidMomentumRemovalFrequency(0)         # required with open faces
    for face, sign in ((LBMForce.ZMin, -1.0), (LBMForce.ZMax, 1.0)):
        force.setFaceBoundary(face, LBMForce.DensityVelocity)
        force.setFaceVelocity(face, mm.Vec3(sign*v, 0, 0))
        force.setFaceDensity(face, force.getFluidDensity())
    for i in range(system.getNumParticles()):
        force.addParticle(i)
    system.addForce(force)                            # the last force of the System, as the centred drag requires
    integrator = mm.VerletIntegrator(args.dt)

    topology = app.Topology()
    topology.setPeriodicBoxVectors([mm.Vec3(box[0], 0, 0), mm.Vec3(0, box[1], 0), mm.Vec3(0, 0, box[2])])
    chain = None
    for i, name in enumerate(names):
        if i == 0 or chains[i] != chains[i - 1]:
            chain = topology.addChain(chains[i])
        topology.addAtom('CA', app.element.carbon, topology.addResidue(name, chain))
    platform, properties = select_platform(args.platform, args.precision)
    simulation = app.Simulation(topology, system, integrator, platform, properties)
    simulation.context.setPositions(positions)

    dxl, dtl, tau = force.getLatticeParametersInContext(simulation.context)
    rate = 2*v/((nodes[2] + 1)*dx)
    print('Platform %s; %d beads, %d elastic bonds; box %g x %g x %g nm, %d x %d x %d nodes' % (
        platform.getName(), len(names), len(pairs), *box, *nodes))
    print('Viscosity %g nm^2/ps (tau %.4f), %g K, friction %g 1/ps, %s drag%s' % (
        args.viscosity, tau, args.temperature, args.friction, args.drag.lower(),
        ', fluctuating fluid' if fluctuations else ''))
    print('Lattice: dx %g nm, dt %g ps, tau %.4f; fluid density %g kg/m^3; %s stencil' % (
        dxl.value_in_unit(unit.nanometer), dtl.value_in_unit(unit.picosecond), tau, args.density, args.stencil))
    print('Faces at -/+ %g nm/ps along x (Mach %.4f): shear rate %.5f 1/ps, rotation of the flow %.5f rad/ps about y'
          % (v, v/(dx/(math.sqrt(3)*args.dt)), rate, rate/2))
    if args.wall_potential != 'none':
        print('Wall potential %s of the faces z = %g and %g nm: epsilon %g kJ/mol, sigma %g nm' % (
            args.wall_potential, -0.5*dx, (nodes[2] - 0.5)*dx, args.wall_epsilon, args.wall_sigma))

    check_inputs(args, system, integrator)
    checkpointFile = args.output + '.chk'
    reference = positions
    if args.restart:
        openmmlbm.loadCheckpoint(checkpointFile, simulation.context, force)
        print('Restarted from %s at step %d' % (checkpointFile, simulation.currentStep))
        reference = np.load(args.output + '_reference.npy')
    else:
        simulation.context.setVelocitiesToTemperature(args.temperature, args.seed)
        simulation.minimizeEnergy(tolerance=100*unit.kilojoule_per_mole/unit.nanometer, maxIterations=500000)
        simulation.context.setVelocitiesToTemperature(args.temperature, args.seed + 1)
        reference = simulation.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
            unit.nanometer)
        np.save(args.output + '_reference.npy', reference)
        # The fluid starts with the linear profile of the Couette flow, in lattice units.
        k = np.arange(nodes[0]*nodes[1]*nodes[2])//(nodes[0]*nodes[1])
        u = np.zeros((len(k), 3))
        u[:, 0] = flow(k*dx)*args.dt/dx
        force.setFluidState(simulation.context, equilibrium_deviation(np.ones(len(k)), u).ravel().tolist())

    append = args.restart
    dcdFile = args.output + '.dcd'
    if args.restart:
        step = simulation.currentStep
        time = simulation.context.getTime().value_in_unit(unit.picosecond)
        truncate(args.output + '.log', step)
        truncate(args.output + '_temperature.txt', step)
        for file, first, last in motion_files(args.output, ranges):
            truncate(file, time)
        truncate(args.output + '_profile.txt', time)
        truncate_pvd(args.output + '.pvd', time)
        dcdFile = '%s_%d.dcd' % (args.output, step)
    simulation.reporters.append(app.DCDReporter(dcdFile, args.report))
    simulation.reporters.append(app.StateDataReporter(args.output + '.log', args.report, step=True, time=True,
                                                      potentialEnergy=True, speed=True, separator='\t',
                                                      append=append))
    temperatureFile = open(args.output + '_temperature.txt', 'a' if append else 'w')
    simulation.reporters.append(openmmlbm.LBMTemperatureReporter(temperatureFile, args.report, force))
    start = simulation.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    for file, first, last in motion_files(args.output, ranges):
        simulation.reporters.append(MotionReporter(file, args.report, weights, reference, flow, append, start, first,
                                                   last))
    if args.profile > 0:
        simulation.reporters.append(ProfileReporter(args.output + '_profile.txt', args.profile, force, nodes, append))
    if args.checkpoint > 0:
        simulation.reporters.append(openmmlbm.LBMCheckpointReporter(checkpointFile, args.checkpoint, force))
    if args.vtk > 0:
        simulation.reporters.append(openmmlbm.LBMVTKReporter(args.output, args.vtk, force, append=append))
    simulation.step(max(0, args.steps - simulation.currentStep))

    z0 = 0.5*(nodes[2] - 1)*dx
    for file, first, last in motion_files(args.output, ranges):
        motion = np.loadtxt(file, ndmin=2)
        if len(motion) > 0:
            print('%s: centre of mass at z = %.3f nm, %.3f nm from the plane at rest; angle about y %.3f rad in %.1f '
                  'ps: mean rate %.5f rad/ps (the flow turns at %.5f)' % (
                      file, motion[-1, 3], motion[-1, 3] - z0, motion[-1, 9], motion[-1, 0],
                      motion[-1, 9]/motion[-1, 0], rate/2))
    temperature = np.loadtxt(args.output + '_temperature.txt', ndmin=2)
    print('Mean temperature of the beads over %d reports: %.1f K' % (len(temperature), temperature[:, 2].mean()))
    print('Files written with prefix', args.output)


if __name__ == '__main__':
    main()
