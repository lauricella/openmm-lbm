# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""Run the OPEP8 coarse-grained model of proteins (opep8.py) in a lattice Boltzmann fluid.

It builds the model of a protein from an all-atom PDB file (--all-atom) or from a PDB file with one
particle per residue (--pdb, as --write-beads writes it), with the folded domains given by --domain or --domains (no
domain: a disordered protein), couples every particle to a lattice Boltzmann fluid, minimizes the energy and runs
--steps steps with the VerletIntegrator; LBMForce is the thermostat.  It prints the energy of the chain bonds, of
the elastic network and of the nonbonded terms before and after the minimization, then step, potential energy and
temperature every --report steps.  Defaults: 310 K, friction 10/ps, kinematic viscosity 0.696 nm^2/ps (water at
310 K), density 1000 kg/m^3 (--density), lattice spacing 0.5 nm, time step 10 fs, box 20 nm, nearest-node coupling
(--stencil, docs/user_guide/interpolation.md).  The lattice spacing, time step and relaxation time tau that the plugin
uses are printed at the start.
"""

import argparse
import sys

import openmm as mm
import openmm.app as app
import openmm.unit as unit

import opep8


def describe(domains):
    return ', '.join('%d-%d' % domain for domain in domains) or 'none'


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--all-atom', metavar='PDB', help='all-atom PDB file, converted to one particle per residue')
    source.add_argument('--pdb', help='PDB file with one particle per residue (as written by --write-beads)')
    domains = parser.add_mutually_exclusive_group()
    domains.add_argument('--domain', type=int, nargs=2, metavar=('FIRST', 'LAST'),
                         help='one folded domain, residues counted from 1 in the whole structure')
    domains.add_argument('--domains', metavar='FILE',
                         help='folded domains of every chain, one line per chain (opep8.read_domains())')
    parser.add_argument('--write-beads', metavar='PDB', help='write the particles, centred in the box, to this file')
    parser.add_argument('--box', type=float, default=20.0, help='side of the cubic box (nm, default 20)')
    parser.add_argument('--spacing', type=float, default=0.5, help='lattice spacing (nm, default 0.5)')
    parser.add_argument('--temperature', type=float, default=310.0, help='temperature (K, default 310)')
    parser.add_argument('--friction', type=float, default=10.0, help='friction per unit mass (1/ps, default 10)')
    parser.add_argument('--viscosity', type=float, default=0.696,
                        help='kinematic viscosity (nm^2/ps, default 0.696, water at 310 K)')
    parser.add_argument('--drag', choices=('Explicit', 'Centered'), default='Explicit',
                        help='drag scheme of LBMForce (default Explicit)')
    parser.add_argument('--stencil', choices=('NearestNode', 'Trilinear', 'ThreePoint', 'Keys'), default='NearestNode',
                        help='interpolation stencil of the coupling (default NearestNode)')
    parser.add_argument('--density', type=float, default=1000.0, help='fluid density (kg/m^3, default 1000)')
    parser.add_argument('--fluid-fluctuations', action='store_true', help='fluctuating fluid')
    parser.add_argument('--dt', type=float, default=0.01, help='time step (ps, default 0.01)')
    parser.add_argument('--steps', type=int, default=1000, help='steps after the minimization (default 1000)')
    parser.add_argument('--report', type=int, default=100, help='steps between reports (default 100)')
    parser.add_argument('--dcd', help='write the trajectory to this DCD file')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default 1)')
    parser.add_argument('--platform', help='OpenMM platform (default CUDA, then OpenCL, then Reference)')
    parser.add_argument('--precision', choices=('single', 'mixed', 'double'), default='mixed',
                        help='precision on CUDA, OpenCL and HIP (default mixed)')
    return parser.parse_args()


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


def main():
    from openmmlbm import LBMForce
    args = parse_arguments()
    if args.all_atom:
        names, chains, positions = opep8.side_chain_beads(args.all_atom)
    else:
        names, chains, positions = opep8.read_beads(args.pdb)
    positions = opep8.centred(positions, args.box)
    if args.write_beads:
        opep8.write_beads(args.write_beads, names, chains, positions, args.box)
    domains = opep8.read_domains(args.domains, chains) if args.domains else (
        [tuple(args.domain)] if args.domain else [])
    types = opep8.residue_types(names, domains)
    bonds = opep8.chain_bonds(chains, domains)
    pairs = opep8.elastic_network(positions, domains)
    system = opep8.create_system(types, args.box, bonds, pairs)

    nodes = round(args.box/args.spacing)
    if abs(nodes*args.spacing - args.box) > 1e-9*args.box:
        raise ValueError('the box must be a whole number of lattice spacings')
    force = LBMForce()
    force.setGridSize(nodes, nodes, nodes)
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
    force.setForceGroup(3)
    system.addForce(force)              # the last force of the System, as the centred drag requires

    topology = app.Topology()
    topology.setPeriodicBoxVectors([mm.Vec3(args.box, 0, 0), mm.Vec3(0, args.box, 0), mm.Vec3(0, 0, args.box)])
    chain = None
    for i, kind in enumerate(types):
        if i == 0 or chains[i] != chains[i - 1]:
            chain = topology.addChain(chains[i])
        topology.addAtom('CA', app.element.carbon, topology.addResidue(names[i], chain))
    platform, properties = select_platform(args.platform, args.precision)
    simulation = app.Simulation(topology, system, mm.VerletIntegrator(args.dt), platform, properties)
    simulation.context.setPositions(positions)

    disordered = sum(kind.startswith('D') for kind in types)
    print('%s: %d particles in %d chain%s; folded domains %s; %d residues with a disordered type' % (
        args.all_atom or args.pdb, len(types), len(opep8.chain_ranges(chains)),
        '' if len(opep8.chain_ranges(chains)) == 1 else 's', describe(domains), disordered))
    print('%d chain bonds, %d elastic bonds; platform %s; box %g nm, %d^3 nodes' % (
        len(bonds), len(pairs), simulation.context.getPlatform().getName(), args.box, nodes))
    dx, dt, tau = force.getLatticeParametersInContext(simulation.context)
    print('Lattice: dx %g nm, dt %g ps, tau %.4f; fluid density %g kg/m^3; %s stencil; %s drag%s' % (
        dx.value_in_unit(unit.nanometer), dt.value_in_unit(unit.picosecond), tau, args.density, args.stencil,
        args.drag.lower(), ', fluctuating fluid' if args.fluid_fluctuations else ''))
    print('Energy (kJ/mol) of the chain bonds, elastic network, nonbonded terms: %.1f %.1f %.1f'
          % tuple(opep8.energies(simulation.context)))
    simulation.minimizeEnergy(tolerance=100*unit.kilojoule_per_mole/unit.nanometer, maxIterations=500000)
    print('After the minimization:                                               %.1f %.1f %.1f'
          % tuple(opep8.energies(simulation.context)))
    simulation.context.setVelocitiesToTemperature(args.temperature, args.seed)
    simulation.reporters.append(app.StateDataReporter(sys.stdout, args.report, step=True, potentialEnergy=True,
                                                      temperature=True, speed=True))
    if args.dcd:
        simulation.reporters.append(app.DCDReporter(args.dcd, args.report))
    simulation.step(args.steps)


if __name__ == '__main__':
    main()
