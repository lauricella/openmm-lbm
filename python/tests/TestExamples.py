# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""Run every script of examples/ for a few steps on the Reference platform, so that they keep working."""

import os
import subprocess
import sys

import pytest

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'examples')

CASES = [
    ('particle/kick.py', ['--nodes', '12', '--steps', '5']),
    ('particle/kick.py', ['--preset', 'alanine', '--nodes', '12', '--steps', '5']),
    ('particle/kick.py', ['--nodes', '12', '--steps', '5', '--no-lb']),
    ('particle/thermal.py', ['--steps', '20', '--seed', '3']),
    ('particle/thermal.py', ['--beads', '4', '--steps', '20', '--seed', '3', '--removal', '1']),
    ('particle/uniform_flow.py', ['--nodes', '12', '--steps', '20', '--interval', '10']),
    ('fluid/initial_state.py', ['--nodes', '16', '--steps', '20', '--interval', '10', '--save', 'state.npz']),
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--box', '10', '--steps', '20', '--report', '10']),
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--steps', '20', '--report', '10', '--no-lb']),
    ('cocomo/diffusion.py', ['--preset', 'rlp', '--box', '10', '--steps', '20', '--report', '10']),
    ('cocomo/kick.py', ['--preset', 'peptide', '--nodes', '24', '--steps', '5']),
    ('cocomo/kick.py', ['--preset', 'ubiquitin', '--nodes', '24', '--steps', '5']),
    ('cocomo/kick.py', ['--preset', 'ubiquitin', '--nodes', '24', '--steps', '5', '--no-lb']),
    ('particle/kick.py', ['--nodes', '12', '--steps', '5', '--drag', 'Centered']),
    ('particle/thermal.py', ['--beads', '4', '--steps', '20', '--seed', '3', '--drag', 'Centered']),
    ('particle/uniform_flow.py', ['--nodes', '12', '--steps', '20', '--interval', '10', '--drag', 'Centered']),
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--box', '10', '--steps', '20', '--report', '10', '--drag', 'Centered']),
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--box', '10', '--steps', '20', '--report', '10', '--drag', 'Centered',
                             '--fluid-fluctuations', '--vtk', '10']),
    ('cocomo/kick.py', ['--preset', 'peptide', '--nodes', '24', '--steps', '5', '--drag', 'Centered']),
    ('cocomo/kick.py', ['--preset', 'sod1', '--box', '9', '--steps', '5']),
    ('cocomo/kick.py', ['--preset', 'sod1', '--box', '9', '--steps', '5', '--domain', '1', '110']),
    ('cocomo/kick.py', ['--preset', 'sod1', '--box', '9', '--steps', '5', '--temperature', '300', '--fluid-fluctuations',
                        '--drag', 'Centered', '--equilibration', '5', '--repeats', '2']),
    # the viscosity and the temperature, which every simulation script takes (examples/README.md)
    ('particle/kick.py', ['--nodes', '12', '--steps', '5', '--viscosity', '3', '--temperature', '300']),
    ('particle/kick.py', ['--nodes', '12', '--steps', '5', '--temperature', '300', '--no-lb']),
    ('particle/thermal.py', ['--steps', '20', '--seed', '3', '--viscosity', '5', '--temperature', '0']),
    ('particle/uniform_flow.py', ['--nodes', '12', '--steps', '20', '--interval', '10', '--viscosity', '3',
                                  '--temperature', '300']),
    ('fluid/initial_state.py', ['--nodes', '16', '--steps', '20', '--interval', '10', '--temperature', '298']),
    ('cocomo/kick.py', ['--preset', 'peptide', '--nodes', '24', '--steps', '5', '--viscosity', '1.0035',
                        '--temperature', '298']),
    ('cocomo/kick.py', ['--preset', 'peptide', '--nodes', '24', '--steps', '5', '--temperature', '298', '--no-lb']),
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--box', '10', '--steps', '20', '--report', '10', '--temperature',
                             '0']),
    ('cocomo/shear.py', ['--box', '10', '10', '--height', '12', '--steps', '20', '--report', '10']),
    ('cocomo/shear.py', ['--box', '10', '10', '--height', '12', '--steps', '20', '--report', '10', '--velocity', '1',
                         '--no-fluid-fluctuations', '--drag', 'Explicit']),
    ('cocomo/poiseuille.py', ['--box', '10', '10', '--height', '12', '--steps', '20', '--report', '10']),
    ('cocomo/shear.py', ['--box', '10', '10', '--height', '12', '--steps', '20', '--report', '10', '--wall-potential',
                         'wca']),
    ('cocomo/poiseuille.py', ['--box', '10', '10', '--height', '12', '--steps', '20', '--report', '10',
                              '--wall-potential', 'hertz', '--wall-epsilon', '50', '--wall-sigma', '0.8']),
    ('cocomo/poiseuille.py', ['--box', '10', '10', '--height', '14', '--steps', '20', '--report', '10', '--position',
                              '-2', '--no-fluid-fluctuations', '--drag', 'Explicit', '--vtk', '10']),
    ('opep/main.py', ['--pdb', os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.pdb'), '--domain', '1', '110', '--box',
                       '9', '--steps', '5', '--report', '5']),
    ('opep/main.py', ['--pdb', os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.pdb'), '--box', '9', '--steps', '5',
                       '--report', '5', '--drag', 'Centered', '--fluid-fluctuations', '--write-beads', 'beads.pdb']),
    ('opep/main.py', ['--preset', 'smoke', '--steps', '20', '--report', '10']),
    ('opep/main.py', ['--preset', 'smoke', '--steps', '20', '--report', '10', '--no-lb']),
    ('opep/main.py', ['--preset', 'smoke', '--steps', '20', '--report', '10', '--drag', 'Centered',
                      '--fluid-fluctuations', '--stencil', 'ThreePoint', '--vtk', '10']),
    ('opep/main.py', ['--preset', 'smoke', '--steps', '20', '--report', '10', '--flow', 'poiseuille', '--velocity',
                      '0.2', '--box', '10', '10', '12', '--drag', 'Centered', '--fluid-fluctuations']),
    ('opep/main.py', ['--preset', 'smoke', '--steps', '20', '--report', '10', '--flow', 'couette', '--velocity', '0',
                      '--wall-potential', 'hertz', '--wall-epsilon', '50', '--wall-sigma', '0.8', '--profile', '0',
                      '--vtk', '10']),
]


@pytest.mark.parametrize('script,arguments', CASES, ids=['%s %s' % (s, ' '.join(a)) for s, a in CASES])
def test_example_runs(script, arguments, tmp_path):
    command = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference'] + arguments
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('script, first, second', [
    ('particle/thermal.py', ['--beads', '4'], ['--particles', '4']),
    ('particle/kick.py', ['--preset', 'bead'], ['--preset', 'particle'])], ids=['--particles', 'preset particle'])
def test_bead_and_particle_names(tmp_path, script, first, second):
    """The second names of the options (--particles, the preset particle) give the same run as the first ones."""
    common = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference', '--nodes', '12',
              '--steps', '5']
    if script.endswith('thermal.py'):
        common += ['--seed', '3']
    outputs = []
    for i, names in enumerate([first, second]):
        result = subprocess.run(common + names + ['--output', 'run%d.txt' % i], cwd=tmp_path, capture_output=True,
                                text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        outputs.append((tmp_path/('run%d.txt' % i)).read_text())
    assert outputs[0] == outputs[1]


def test_kick_repeats(tmp_path):
    """At zero temperature the kicks of --repeats are all the same: their mean is the single kick, with zero error."""
    import numpy as np
    common = [sys.executable, os.path.join(EXAMPLES, 'cocomo', 'kick.py'), '--platform', 'Reference', '--preset',
              'peptide', '--nodes', '24', '--steps', '10']
    for name, extra in (('one.txt', []), ('three.txt', ['--repeats', '3'])):
        result = subprocess.run(common + extra + ['--output', name], cwd=tmp_path, capture_output=True, text=True,
                                timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
    one, three = np.loadtxt(tmp_path/'one.txt'), np.loadtxt(tmp_path/'three.txt')
    assert three.shape == (11, 10)
    assert np.array_equal(three[:, :9], one)
    assert np.all(three[:, 9] < 1e-12)         # zero up to the rounding of the mean of equal numbers


STENCIL_RUNS = [
    # script, arguments, default density (kg/m^3), file compared (None: the state reports on the standard output)
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--box', '10', '--steps', '20', '--report', '10', '--output', 'run'],
     '1000', 'run_com.txt'),
    ('cocomo/kick.py', ['--preset', 'peptide', '--nodes', '24', '--steps', '5', '--output', 'run.txt'], '993', 'run.txt'),
    ('cocomo/shear.py', ['--box', '10', '10', '--height', '12', '--steps', '20', '--report', '10', '--output', 'run'],
     '1000', 'run_motion.txt'),
    ('cocomo/poiseuille.py', ['--box', '10', '10', '--height', '12', '--steps', '20', '--report', '10', '--output',
                              'run'], '1000', 'run_motion.txt'),
    ('opep/main.py', ['--pdb', os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.pdb'), '--box', '9', '--steps', '5',
                       '--report', '5'], '993.3', None),
]


@pytest.mark.parametrize('script,arguments,density,output', STENCIL_RUNS, ids=[run[0] for run in STENCIL_RUNS])
def test_stencil_and_density(tmp_path, script, arguments, density, output):
    """--stencil and --density of the COCOMO2 and OPEP8 drivers: given at their defaults they leave the run as it is
    without them, the three-point stencil changes it, and the line of the lattice parameters names the stencil."""
    def run(extra, name):
        workdir = tmp_path/name
        workdir.mkdir()
        command = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference'] + arguments + extra
        result = subprocess.run(command, cwd=workdir, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        lattice = [line for line in result.stdout.splitlines() if line.startswith('Lattice:')]
        assert lattice, result.stdout
        if output:
            return (workdir/output).read_text(), lattice[0]
        # the rows of StateDataReporter: step, potential energy, temperature (the speed left out)
        rows = [line.split(',')[:3] for line in result.stdout.splitlines() if line[:1].isdigit() and ',' in line]
        assert rows, result.stdout
        return rows, lattice[0]

    default, line = run([], 'default')
    explicit, _ = run(['--stencil', 'NearestNode', '--density', density], 'explicit')
    other, other_line = run(['--stencil', 'ThreePoint'], 'threepoint')
    assert 'NearestNode stencil' in line and 'fluid density %g kg/m^3' % float(density) in line
    assert 'ThreePoint stencil' in other_line
    assert explicit == default
    assert other != default


def _pdb(atoms):
    """PDB lines for (residue name, residue number, atom name, element, x, y, z in Angstrom)."""
    return ''.join('ATOM  %5d %-4s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n' % (
        i + 1, name, res, num, x, y, z, element) for i, (res, num, name, element, x, y, z) in enumerate(atoms))


def test_surface_exact_cases():
    """surface.py against exact areas: an isolated atom, two overlapping spheres (spherical cap), a buried atom."""
    import math
    import numpy as np
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import surface
    R = surface.RADII['C'] + 0.14
    # one atom: the whole grown sphere
    areas = surface.atom_areas(np.zeros((1, 3)), np.array([surface.RADII['C']]))
    assert abs(areas[0] - 4*math.pi*R**2) < 1e-12
    # two atoms at a distance d < 2R: each loses a cap of height h = R - d/2; 50 random distances and orientations
    rng = np.random.default_rng(5)
    errors = []
    for _ in range(50):
        d, u = rng.uniform(0.05, 0.6), rng.normal(size=3)
        areas = surface.atom_areas(np.array([[0, 0, 0], d*u/np.linalg.norm(u)]), np.full(2, surface.RADII['C']))
        errors.append(np.abs(areas - (4*math.pi*R**2 - 2*math.pi*R*(R - d/2))).max()/(4*math.pi*R**2))
    assert np.mean(errors) < 3e-3 and np.max(errors) < 1e-2
    # an atom inside an octahedron of atoms 0.25 nm away is not accessible
    centre = [[0, 0, 0]] + [[s*0.25*(k == 0), s*0.25*(k == 1), s*0.25*(k == 2)] for k in range(3) for s in (1, -1)]
    areas = surface.atom_areas(np.array(centre, dtype=float), np.full(7, surface.RADII['C']))
    assert areas[0] == 0


def test_surface_script(tmp_path):
    """surface.py writes one area per residue, leaves out hydrogens and water, and refuses a coarse-grained file."""
    import numpy as np
    pdb = tmp_path/'two.pdb'
    pdb.write_text(_pdb([('ALA', 1, ' CA ', 'C', 0, 0, 0), ('ALA', 1, ' HA ', 'H', 1.0, 0, 0),
                         ('GLY', 2, ' CA ', 'C', 30, 0, 0), ('HOH', 3, ' O  ', 'O', 0, 30, 0)]))
    script = os.path.join(EXAMPLES, 'cocomo', 'surface.py')
    result = subprocess.run([sys.executable, script, str(pdb), '--output', 'two.surface'], cwd=tmp_path,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    areas = np.loadtxt(tmp_path/'two.surface')
    assert areas.shape == (2,)
    assert np.allclose(areas, 4*np.pi*(0.17 + 0.14)**2, rtol=0, atol=1e-3)       # isolated carbons, no hydrogen
    result = subprocess.run([sys.executable, script, os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.pdb')],
                            cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode != 0 and 'all-atom' in result.stderr
    # --chain keeps one copy of a crystal structure: the touching atom of chain B no longer hides part of chain A
    pair = tmp_path/'pair.pdb'
    lines = _pdb([('ALA', 1, ' CA ', 'C', 0, 0, 0), ('ALA', 1, ' CA ', 'C', 4.0, 0, 0)]).splitlines(keepends=True)
    pair.write_text(lines[0] + lines[1][:21] + 'B' + lines[1][22:])          # second atom in chain B
    for chains, expected in (([], 2), (['--chain', 'A'], 1)):
        result = subprocess.run([sys.executable, script, str(pair), '--output', 'pair.surface'] + chains, cwd=tmp_path,
                                capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        areas = np.atleast_1d(np.loadtxt(tmp_path/'pair.surface'))
        assert len(areas) == expected
    assert abs(areas[0] - 4*np.pi*(0.17 + 0.14)**2) < 1e-3         # the file has three decimals


def test_fluid_state_restart(tmp_path):
    """Loading the saved state continues the run exactly: two runs of 20 steps give the run of 40 steps."""
    script = os.path.join(EXAMPLES, 'fluid', 'initial_state.py')
    common = [sys.executable, script, '--platform', 'Reference', '--nodes', '16', '--interval', '20']
    def run(arguments):
        result = subprocess.run(common + arguments, cwd=tmp_path, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout.splitlines()
    whole = run(['--steps', '40'])
    run(['--steps', '20', '--save', 'half.npz'])
    second = run(['--steps', '20', '--load', 'half.npz'])
    assert whole[-1] == second[-1]


def test_plot(tmp_path):
    pytest.importorskip('matplotlib')
    data = tmp_path/'data.txt'
    data.write_text('# t v\n0 1\n1 0.5\n2 0.25\n')
    command = [sys.executable, os.path.join(EXAMPLES, 'plot.py'), str(data), '--logy', '--output', 'p.png']
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path/'p.png').exists()


def test_msd(tmp_path):
    """msd.py recovers the diffusion coefficient of a random walk, within its statistical error."""
    import numpy as np
    rng = np.random.default_rng(0)
    D, dt = 0.002, 100.0
    x = np.cumsum(rng.normal(0, np.sqrt(2*D*dt), (20000, 3)), axis=0)
    np.savetxt(tmp_path/'com.txt', np.column_stack([dt*np.arange(len(x)), x]))
    command = [sys.executable, os.path.join(EXAMPLES, 'cocomo', 'msd.py'), 'com.txt']
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    line = [l for l in result.stdout.splitlines() if l.startswith('D = ')][0]
    assert abs(float(line.split()[2]) - D*1e3) < 0.2*D*1e3


def test_cocomo2_parameters():
    """The COCOMO2 builder: masses, exclusions and elastic network of SOD1."""
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import numpy as np
    import cocomo2
    names, chains, positions = cocomo2.read_beads(os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.pdb'))
    assert len(names) == 110 and set(chains) == {'P001'}
    pairs = cocomo2.elastic_network(positions, [(2, 109)])
    assert len(pairs) == 478
    assert all(j - i >= 3 and r0 < 0.9 for i, j, r0 in pairs)
    xi = cocomo2.exposure(names, np.loadtxt(os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.surface')), [(1, 108)])
    assert xi[108] == xi[109] == 1 and 0 <= xi.min() and xi.max() <= 1
    system = cocomo2.create_system(names, chains, 15.0, xi, pairs)
    assert abs(sum(system.getParticleMass(i)._value for i in range(110)) - sum(cocomo2.RESIDUES[n][0] for n in names)) < 1e-9


@pytest.mark.parametrize('options, ranges', [([], [(2, 109)]),
                                              (['--domain', '1', '110'], [(1, 110)]),
                                              (['--domain', '1', '110', '--enm-domain', '2', '109'], [(2, 109)])],
                         ids=['preset', 'domain alone', 'both'])
def test_diffusion_domain(tmp_path, options, ranges):
    """--domain alone sets the residues of the elastic network too; the SOD1 presets and --enm-domain keep 2-109."""
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import re
    import cocomo2
    names, chains, positions = cocomo2.read_beads(os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.pdb'))
    expected = len(cocomo2.elastic_network(positions, ranges))
    script = os.path.join(EXAMPLES, 'cocomo', 'diffusion.py')
    command = [sys.executable, script, '--platform', 'Reference', '--preset', 'smoke', '--box', '10', '--steps', '2',
               '--report', '1', '--checkpoint', '0'] + options
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert int(re.search(r'(\d+) elastic bonds', result.stdout).group(1)) == expected


@pytest.mark.parametrize('variant', ['still fluid', 'fluctuating fluid', 'restraints', 'reference'])
def test_diffusion_restart(tmp_path, variant):
    """A run split in two with --checkpoint and --restart gives the same output as an uninterrupted run, also with
    restraints, whose anchors the restart takes again from the structure, and with a reference structure, which the
    restart reads again (ubiquitin started from the particles of OPEP8, the elastic network and the surfaces from
    1UBQ)."""
    script = os.path.join(EXAMPLES, 'cocomo', 'diffusion.py')
    common = [sys.executable, script, '--platform', 'Reference', '--preset', 'smoke', '--box', '10', '--checkpoint', '20']
    suffixes = ['_com.txt', '_temperature.txt']
    if variant == 'fluctuating fluid':                   # the fluid temperature every 10 reports: at 20, 40, 60
        common += ['--report', '2', '--drag', 'Centered', '--fluid-fluctuations']
        suffixes.append('_fluid_temperature.txt')
    else:
        common += ['--report', '10']
    if variant == 'restraints':
        common += ['--restrain', '1', '50', '110']
    if variant == 'reference':
        ubq = os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb')
        opep8 = _opep8()
        opep8.write_beads(str(tmp_path/'side.pdb'), *opep8.side_chain_beads(ubq))
        common += ['--pdb', 'side.pdb', '--reference', ubq, '--domain', '1', '72']
    def run(arguments):
        result = subprocess.run(common + arguments, cwd=tmp_path, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout
    whole = run(['--steps', '60', '--output', 'whole'])
    if variant == 'reference':
        assert ('1ubq.pdb: elastic network from its alpha carbons, surfaces from its atoms, each chain alone; RMSD of '
                'the domains from the starting structure 0.264 nm (1-72)') in whole
    run(['--steps', '30', '--output', 'split'])          # stops 10 steps after the checkpoint at step 20
    assert 'Restarted from split.chk at step 20' in run(['--steps', '60', '--output', 'split', '--restart'])
    for suffix in suffixes:
        assert (tmp_path/('whole' + suffix)).read_text() == (tmp_path/('split' + suffix)).read_text()
    assert (tmp_path/'split_20.dcd').exists()


@pytest.mark.parametrize('variant', ['lb', 'fluctuations', 'no-lb', 'restraints', 'reference'])
def test_opep_main_restart(tmp_path, variant):
    """opep/main.py: a run split in two with --checkpoint and --restart gives the same output as an uninterrupted run,
    with the fluid, with a fluctuating fluid, with Langevin dynamics, with restraints, whose anchors the restart
    takes again from the structure, and with a reference structure, which the restart reads again (ubiquitin started
    from the beads of COCOMO2, the elastic network from 1UBQ); the default files and prefix."""
    script = os.path.join(EXAMPLES, 'opep', 'main.py')
    common = [sys.executable, script, '--platform', 'Reference', '--preset', 'smoke', '--checkpoint', '20']
    suffixes = ['_com.txt', '_temperature.txt']
    if variant == 'fluctuations':                        # the fluid temperature every 10 reports: at 20, 40, 60
        common += ['--report', '2', '--drag', 'Centered', '--fluid-fluctuations']
        suffixes.append('_fluid_temperature.txt')
    elif variant == 'no-lb':
        common += ['--report', '10', '--no-lb']
    elif variant == 'restraints':
        common += ['--report', '10', '--restrain', '1', '40', '76']
    elif variant == 'reference':
        ubq = os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb')
        sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
        import cocomo2
        cocomo2.write_beads(str(tmp_path/'alpha.pdb'), *cocomo2.alpha_carbon_beads(ubq))
        common += ['--report', '10', '--pdb', 'alpha.pdb', '--reference', ubq, '--domain', '1', '72']
    else:
        common += ['--report', '10']
    def run(arguments):
        result = subprocess.run(common + arguments, cwd=tmp_path, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout
    whole = run(['--steps', '60', '--output', 'whole'])
    if variant == 'reference':
        assert ('1ubq.pdb: elastic network from its side-chain centres (alpha carbons for GLY, ALA and PRO); RMSD of '
                'the domains from the starting structure 0.264 nm (1-72)') in whole
    run(['--steps', '30', '--output', 'split'])          # stops 10 steps after the checkpoint at step 20
    assert 'Restarted from split.chk at step 20' in run(['--steps', '60', '--output', 'split', '--restart'])
    for suffix in suffixes:
        assert (tmp_path/('whole' + suffix)).read_text() == (tmp_path/('split' + suffix)).read_text()
    assert (tmp_path/'split_20.dcd').exists()
    default = run(['--steps', '20'])                     # the checkpoint at step 20 too
    prefix = {'lb': 'smoke_lb_on', 'fluctuations': 'smoke_lb_on_centered_fluct', 'no-lb': 'smoke_lb_off',
              'restraints': 'smoke_lb_on', 'reference': 'smoke_lb_on'}[variant]
    assert 'Files written with prefix %s' % prefix in default
    files = ['.dcd', '.log', '_temperature.txt', '_com.txt', '_final.xml', '.chk']
    if variant != 'no-lb':
        files.append('_fluid.npz')
    for suffix in files:
        assert (tmp_path/(prefix + suffix)).exists(), prefix + suffix


def test_opep_main_preset(tmp_path):
    """opep/main.py --preset smoke: all-atom ubiquitin from data/1ubq.pdb, 76 particles, folded domain 1-72 and the
    flexible tail 73-76, four residues outside the domain (LEU 73 and ARG 74 take a disordered type, GLY 75 and 76
    keep theirs), so that the run has folded and disordered residues and pairs between them with the eps of
    IDR_EPSILON; box of 10 nm; a structure given on the command line replaces that of the preset, and without a
    structure or a preset the script stops."""
    script = os.path.join(EXAMPLES, 'opep', 'main.py')
    def run(arguments):
        return subprocess.run([sys.executable, script, '--platform', 'Reference', '--steps', '0'] + arguments,
                              cwd=tmp_path, capture_output=True, text=True, timeout=600)
    result = run(['--preset', 'smoke'])
    assert result.returncode == 0, result.stdout + result.stderr
    assert ('1ubq.pdb: 76 particles in 1 chain; folded domains 1-72; 4 residues outside them, 2 with a disordered '
            'type') in result.stdout
    assert 'box 10 nm, 20^3 nodes' in result.stdout
    opep8 = _opep8()
    names, chains, positions = opep8.side_chain_beads(os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb'))
    types = opep8.residue_types(names, [(1, 72)])
    assert types[72:] == ['DLEU', 'DARG', 'GLY', 'GLY']
    assert any((a, b) in opep8._IDR_EPSILON for a in types[:72] for b in types[72:74])
    result = run(['--preset', 'smoke', '--pdb', os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.pdb')])
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'sod1.pdb: 110 particles in 1 chain; folded domains none' in result.stdout
    result = run([])
    assert result.returncode != 0 and '--preset' in result.stderr


@pytest.mark.parametrize('kind, wall, position', [('couette', 'wca', 0.0), ('poiseuille', 'hertz', -1.0)])
def test_opep_main_flow_profile(tmp_path, kind, wall, position):
    """opep/main.py --flow: the fluid starts with the steady profile of fluid/flow.py and keeps it at zero temperature
    on the planes next to the faces or walls, far from the protein (the Couette profile within 1e-5 nm/ps, the file
    has five decimals; the Poiseuille profile of the scheme within 1e-3, as in poiseuille.py, and its solid plane
    holds no fluid); the temperature relative to the flow stays far below the hundreds of kelvin of the flow itself;
    the wall potential acts on the planes -dx/2 and (n_z - 1/2) dx between the Couette faces and dx/2 and
    (n_z - 1/2) dx in the channel; the structure starts --position nm from the plane at rest, (n_z - 1) dx/2, or from
    the centre line, n_z dx/2; the prefix of the files names the flow."""
    import numpy as np
    command = [sys.executable, os.path.join(EXAMPLES, 'opep', 'main.py'), '--platform', 'Reference', '--preset',
               'smoke', '--temperature', '0', '--steps', '20', '--report', '10', '--profile', '10', '--flow', kind,
               '--wall-potential', wall, '--position', str(position), '--write-beads', 'beads.pdb']
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    prefix = 'smoke_lb_on_' + kind
    assert 'Files written with prefix ' + prefix in result.stdout
    profile = np.loadtxt(tmp_path/(prefix + '_profile.txt'), ndmin=2)
    nz, dx, nu, v = 20, 0.5, 0.696, 0.5
    z = np.arange(nz)*dx
    if kind == 'couette':
        exact = v*(2*(np.arange(nz) + 1)/(nz + 1) - 1)
        planes, start, tolerance, near = (-0.25, 9.75), 4.75 + position, 1e-5, (0, 1, 2, nz - 3, nz - 2, nz - 1)
    else:
        g = 8*nu*v/((nz - 1)*dx)**2
        tau = 3*nu*0.01/dx**2 + 0.5
        exact = g/(2*nu)*(z - dx/2)*((nz - 0.5)*dx - z) + g*dx**2*(16*(tau - 0.5)/2 - 3)/(24*nu)
        planes, start, tolerance, near = (0.25, 9.75), 5.0 + position, 1e-3, (1, 2, nz - 2, nz - 1)
        assert np.all(profile[:, 1] == 0)
    assert profile.shape == (2, nz + 1)
    for k in near:
        assert np.all(np.abs(profile[:, 1 + k] - exact[k]) < tolerance)
    assert 'Wall potential %s of the %ss z = %g and %g nm' % (wall, 'face' if kind == 'couette' else 'wall',
                                                               *planes) in result.stdout
    temperature = np.loadtxt(tmp_path/(prefix + '_temperature.txt'), ndmin=2)
    assert len(temperature) == 2 and np.all(temperature[:, 2] < 100)
    beads = _opep8().read_beads(str(tmp_path/'beads.pdb'))[2]
    assert abs(beads[:, 2].mean() - start) < 1e-3                # the PDB file has three decimals in Angstrom


@pytest.mark.parametrize('options, message', [
    (['--no-lb', '--flow', 'couette'], '--flow needs the fluid'),
    (['--wall-potential', 'wca'], '--wall-potential needs the faces or walls of --flow'),
    (['--position', '1', '--velocity', '0.2'], '--velocity, --position need the faces or walls of --flow'),
    (['--flow', 'couette', '--velocity', '3'], 'Mach'),
    (['--flow', 'poiseuille', '--position', '3.5'], 'one lattice spacing of a wall'),
    (['--flow', 'couette', '--position', '-3.5'], 'one lattice spacing of a face'),
    (['--flow', 'couette', '--wall-potential', 'hertz', '--wall-sigma', '-1'], 'positive')],
    ids=['no-lb', 'wall without flow', 'options without flow', 'Mach', 'against a wall', 'against a face', 'sigma'])
def test_opep_main_flow_refuses(tmp_path, options, message):
    """opep/main.py stops with --flow and --no-lb, with the options of the flow and of the wall potential without
    --flow, with a flow faster than Mach 0.1, with a structure that would start within one lattice spacing of a wall
    or of a face, and with a wall potential of negative range."""
    command = [sys.executable, os.path.join(EXAMPLES, 'opep', 'main.py'), '--platform', 'Reference', '--preset',
               'smoke', '--steps', '0'] + options
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode != 0 and message in result.stderr


@pytest.mark.parametrize('kind', ['couette', 'poiseuille'])
def test_opep_main_flow_restart(tmp_path, kind):
    """opep/main.py --flow: a run split in two with --checkpoint and --restart gives the same output as an
    uninterrupted run (temperature relative to the flow, profile of the fluid, centre of mass), with the wall potential
    and the structure away from the plane at rest or from the centre line."""
    script = os.path.join(EXAMPLES, 'opep', 'main.py')
    common = [sys.executable, script, '--platform', 'Reference', '--preset', 'smoke', '--report', '10', '--profile',
              '10', '--checkpoint', '20', '--flow', kind, '--position', '-1', '--wall-potential', 'wca']
    def run(arguments):
        result = subprocess.run(common + arguments, cwd=tmp_path, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout
    run(['--steps', '60', '--output', 'whole'])
    run(['--steps', '30', '--output', 'split'])          # stops 10 steps after the checkpoint at step 20
    assert 'Restarted from split.chk at step 20' in run(['--steps', '60', '--output', 'split', '--restart'])
    for suffix in ('_temperature.txt', '_profile.txt', '_com.txt'):
        assert (tmp_path/('whole' + suffix)).read_text() == (tmp_path/('split' + suffix)).read_text()


@pytest.mark.parametrize('script', ['cocomo/diffusion.py', 'opep/main.py'])
def test_vtk_restart(tmp_path, script):
    """A run of diffusion.py or opep/main.py split in two with --checkpoint and --restart writes the VTK files of an
    uninterrupted run: the collection lists every step once (the restart cuts it at the checkpoint, as shear.py does;
    before, the files written after the checkpoint by the first part were listed twice), and the files written again
    are the same."""
    common = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference', '--preset', 'smoke',
              '--report', '10', '--checkpoint', '20', '--vtk', '10']
    if script == 'cocomo/diffusion.py':
        common += ['--box', '10']
    def run(arguments):
        result = subprocess.run(common + arguments, cwd=tmp_path, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
    run(['--steps', '60', '--output', 'whole'])
    run(['--steps', '30', '--output', 'split'])          # stops 10 steps after the checkpoint at step 20
    run(['--steps', '60', '--output', 'split', '--restart'])
    whole = (tmp_path/'whole.pvd').read_text()
    assert whole.count('<DataSet ') == 18               # six steps, three files each
    assert (tmp_path/'split.pvd').read_text().replace('split_', 'whole_') == whole
    for step in range(10, 70, 10):
        for name in ('density_%010d.vti', 'velocity_%010d.vti', 'particles_%010d.vtp'):
            assert (tmp_path/('whole_' + name % step)).read_bytes() == (tmp_path/('split_' + name % step)).read_bytes()


def test_diffusion_fluid_temperature(tmp_path):
    """With --fluid-fluctuations the fluid is at the temperature of the run: the mean of 10 values on 20^3 nodes
    is within 2% of 298 K (the statistical error is about 1 K)."""
    import numpy as np
    script = os.path.join(EXAMPLES, 'cocomo', 'diffusion.py')
    command = [sys.executable, script, '--platform', 'Reference', '--preset', 'smoke', '--box', '10', '--steps', '200',
               '--report', '2', '--drag', 'Centered', '--fluid-fluctuations', '--output', 'fluct']
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    fluid = np.loadtxt(tmp_path/'fluct_fluid_temperature.txt', ndmin=2)
    assert len(fluid) == 10
    assert abs(fluid[:, 1].mean() - 298) < 0.02*298


def test_shear_profile(tmp_path):
    """shear.py starts the fluid with the steady Couette profile of its faces: at zero temperature the planes next to
    the faces, far from the protein, keep the linear profile u_x = v (2 (k + 1)/(n_z + 1) - 1) (the file has five
    decimals)."""
    import numpy as np
    command = [sys.executable, os.path.join(EXAMPLES, 'cocomo', 'shear.py'), '--platform', 'Reference', '--box', '10',
               '10', '--height', '12', '--temperature', '0', '--steps', '20', '--report', '10', '--profile', '10']
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    profile = np.loadtxt(tmp_path/'shear_profile.txt', ndmin=2)
    nz, v = 24, 0.5
    linear = v*(2*(np.arange(nz) + 1)/(nz + 1) - 1)
    assert profile.shape == (2, nz + 1)
    for k in (0, 1, 2, nz - 3, nz - 2, nz - 1):
        assert np.all(np.abs(profile[:, 1 + k] - linear[k]) < 1e-5)


@pytest.mark.parametrize('options, message', [(['--velocity', '3'], 'Mach'),
                                               (['--report', '10', '--checkpoint', '25'], 'multiple')],
                         ids=['Mach', 'checkpoint'])
def test_shear_refuses(tmp_path, options, message):
    """shear.py refuses faces faster than Mach 0.1 (2.9 nm/ps with the default lattice) and checkpoints between
    two reports."""
    command = [sys.executable, os.path.join(EXAMPLES, 'cocomo', 'shear.py'), '--platform', 'Reference'] + options
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode != 0 and message in result.stderr


def test_shear_restart(tmp_path):
    """A run of shear.py split in two with --checkpoint and --restart gives the same output as an uninterrupted run,
    the accumulated angle of rotation and the VTK files included: the collection lists every step once, and the files
    written after the checkpoint by the first part are written again, the same."""
    script = os.path.join(EXAMPLES, 'cocomo', 'shear.py')
    common = [sys.executable, script, '--platform', 'Reference', '--box', '10', '10', '--height', '12', '--report',
              '10', '--profile', '10', '--checkpoint', '20', '--vtk', '10']
    def run(arguments):
        result = subprocess.run(common + arguments, cwd=tmp_path, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
    run(['--steps', '60', '--output', 'whole'])
    run(['--steps', '30', '--output', 'split'])          # stops 10 steps after the checkpoint at step 20
    run(['--steps', '60', '--output', 'split', '--restart'])
    for suffix in ('_motion.txt', '_profile.txt', '_temperature.txt'):
        assert (tmp_path/('whole' + suffix)).read_text() == (tmp_path/('split' + suffix)).read_text()
    assert (tmp_path/'split_20.dcd').exists()
    assert (tmp_path/'split.pvd').read_text().replace('split_', 'whole_') == (tmp_path/'whole.pvd').read_text()
    for step in range(10, 70, 10):
        for name in ('density_%010d.vti', 'velocity_%010d.vti', 'particles_%010d.vtp'):
            assert (tmp_path/('whole_' + name % step)).read_bytes() == (tmp_path/('split_' + name % step)).read_bytes()


def test_poiseuille_profile(tmp_path):
    """poiseuille.py starts the fluid with the steady profile of the scheme between bounce-back walls (docs/theory.md):
    at zero temperature the planes next to the walls, far from the protein, stay on it within 1e-3 nm/ps (a transient
    of 4e-4 nm/ps, since the fluid starts at equilibrium; a wall misplaced by half a spacing would give 4e-2), the
    solid plane holds no fluid, and the temperature of the beads relative to the flow is far below the 1000 K that the
    translation with the flow would add."""
    import numpy as np
    command = [sys.executable, os.path.join(EXAMPLES, 'cocomo', 'poiseuille.py'), '--platform', 'Reference', '--box',
               '10', '10', '--height', '12', '--temperature', '0', '--steps', '20', '--report', '10', '--profile', '10']
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    profile = np.loadtxt(tmp_path/'poiseuille_profile.txt', ndmin=2)
    nz, dx, nu, v = 24, 0.5, 0.893, 0.5
    g = 8*nu*v/((nz - 1)*dx)**2
    tau = 3*nu*0.01/dx**2 + 0.5
    z = np.arange(nz)*dx
    exact = g/(2*nu)*(z - dx/2)*((nz - 0.5)*dx - z) + g*dx**2*(16*(tau - 0.5)/2 - 3)/(24*nu)
    assert profile.shape == (2, nz + 1)
    assert np.all(profile[:, 1] == 0)
    for k in (1, 2, nz - 2, nz - 1):
        assert np.all(np.abs(profile[:, 1 + k] - exact[k]) < 1e-3)
    temperature = np.loadtxt(tmp_path/'poiseuille_temperature.txt', ndmin=2)
    assert np.all(temperature[:, 2] < 100)


@pytest.mark.parametrize('options, message', [(['--velocity', '3'], 'Mach'),
                                               (['--box', '10', '10', '--height', '12', '--position', '4'], 'wall'),
                                               (['--report', '10', '--checkpoint', '25'], 'multiple')],
                         ids=['Mach', 'wall', 'checkpoint'])
def test_poiseuille_refuses(tmp_path, options, message):
    """poiseuille.py refuses a centre line faster than Mach 0.1, a protein started against a wall and checkpoints
    between two reports."""
    command = [sys.executable, os.path.join(EXAMPLES, 'cocomo', 'poiseuille.py'), '--platform', 'Reference'] + options
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode != 0 and message in result.stderr


def test_poiseuille_restart(tmp_path):
    """A run of poiseuille.py split in two with --checkpoint and --restart gives the same output as an uninterrupted
    run, VTK files included."""
    script = os.path.join(EXAMPLES, 'cocomo', 'poiseuille.py')
    common = [sys.executable, script, '--platform', 'Reference', '--box', '10', '10', '--height', '12', '--report',
              '10', '--profile', '10', '--checkpoint', '20', '--vtk', '10', '--position', '-1']
    def run(arguments):
        result = subprocess.run(common + arguments, cwd=tmp_path, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
    run(['--steps', '60', '--output', 'whole'])
    run(['--steps', '30', '--output', 'split'])          # stops 10 steps after the checkpoint at step 20
    run(['--steps', '60', '--output', 'split', '--restart'])
    for suffix in ('_motion.txt', '_profile.txt', '_temperature.txt'):
        assert (tmp_path/('whole' + suffix)).read_text() == (tmp_path/('split' + suffix)).read_text()
    assert (tmp_path/'split.pvd').read_text().replace('split_', 'whole_') == (tmp_path/'whole.pvd').read_text()
    for step in range(10, 70, 10):
        for name in ('density_%010d.vti', 'velocity_%010d.vti', 'particles_%010d.vtp'):
            assert (tmp_path/('whole_' + name % step)).read_bytes() == (tmp_path/('split_' + name % step)).read_bytes()


@pytest.mark.parametrize('kind', ['wca', 'hertz'])
@pytest.mark.parametrize('lower, upper', [(-0.25, 5.75), (0.25, 5.75)], ids=['open faces', 'bounce-back walls'])
def test_wall_potential(kind, lower, upper):
    """The wall potential of fluid/flow.py (shear.py, poiseuille.py, opep/main.py): energy and force along z of
    particles near the two planes, far from them and in other periodic images, against the formulas; nothing along x
    and y."""
    sys.path.insert(0, os.path.join(EXAMPLES, 'fluid'))
    import numpy as np
    import openmm as mm
    from flow import wall_potential
    epsilon, sigma, height = 2.0, 0.5, 6.0
    z = np.array([lower + 0.15, lower + 0.45, 3.0, upper - 0.3, upper - 0.5, lower + 0.2 + height,
                  lower + 0.35 - 2*height, upper - 0.1 + height])
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, height))
    wall = wall_potential(kind, epsilon, sigma, lower, upper, height)
    for i in range(len(z)):
        system.addParticle(100.0)
        wall.addParticle(i, [])
    system.addForce(wall)
    context = mm.Context(system, mm.VerletIntegrator(0.01), mm.Platform.getPlatformByName('Reference'))
    context.setPositions([mm.Vec3(1.0, 2.0, value) for value in z])
    state = context.getState(getEnergy=True, getForces=True)
    s = z - height*np.floor((z - 0.5*(upper - height + lower))/height)
    distances = (s - lower, upper - s)
    if kind == 'wca':
        def u(d):
            return np.where(d < 2**(1/6)*sigma, 4*epsilon*((sigma/d)**12 - (sigma/d)**6) + epsilon, 0.0)
        def du(d):
            return np.where(d < 2**(1/6)*sigma, 4*epsilon*(-12*sigma**12/d**13 + 6*sigma**6/d**7), 0.0)
    else:
        def u(d):
            return epsilon*np.maximum(0.0, 1 - d/sigma)**2.5
        def du(d):
            return -2.5*epsilon/sigma*np.maximum(0.0, 1 - d/sigma)**1.5
    energy = u(distances[0]).sum() + u(distances[1]).sum()
    force = -du(distances[0]) + du(distances[1])        # d1 grows with z, d2 decreases
    assert abs(state.getPotentialEnergy()._value - energy) < 1e-9*max(1.0, abs(energy))
    forces = np.array(state.getForces()._value)
    assert np.allclose(forces[:, 2], force, rtol=1e-9, atol=1e-9)
    assert np.all(forces[:, :2] == 0)
    assert energy > 0 and np.any(force > 0) and np.any(force < 0)


def test_flow_profiles():
    """The planes and the steady profiles of fluid/flow.py against their formulas: the Couette profile is -v and +v
    one node beyond the faces and zero on the plane at rest, with the shear rate as slope; the Poiseuille profile is
    the slip at the walls and v plus the slip on the centre line, with g = 8 nu v/H^2, and symmetric; the speed of
    sound of the lattice and the Mach check."""
    sys.path.insert(0, os.path.join(EXAMPLES, 'fluid'))
    import argparse
    import flow
    nz, dx, v = 24, 0.5, 0.3
    assert flow.couette_faces(nz, dx) == (-0.25, 11.75)
    couette = flow.couette_profile(v, nz, dx)
    assert abs(couette(-dx) + v) < 1e-15 and abs(couette(nz*dx) - v) < 1e-14
    assert abs(couette(flow.rest_plane(nz, dx))) < 1e-15
    assert abs((couette(3.0) - couette(1.0))/2.0 - flow.couette_shear_rate(v, nz, dx)) < 1e-14
    walls = flow.channel_walls(nz, dx)
    assert walls == (0.25, 11.75)
    width, centre = walls[1] - walls[0], 0.5*(walls[0] + walls[1])
    nu, tau = 0.696, 0.5 + 3*0.696*0.01/dx**2
    g = flow.poiseuille_acceleration(nu, v, width)
    assert abs(g - 8*nu*v/width**2) < 1e-15
    poiseuille = flow.poiseuille_profile(g, nu, nz, dx, tau)
    slip = g*dx**2*(16*(tau - 0.5)/2 - 3)/(24*nu)
    assert abs(poiseuille(walls[0]) - slip) < 1e-15 and abs(poiseuille(walls[1]) - slip) < 1e-15
    assert abs(poiseuille(centre) - (v + slip)) < 1e-14
    assert abs(poiseuille(centre - 2.0) - poiseuille(centre + 2.0)) < 1e-14
    assert abs(flow.sound_speed(0.5, 0.01) - 0.5/(3**0.5*0.01)) < 1e-12
    parser = argparse.ArgumentParser()
    flow.check_mach(parser, 2.88, 0.5, 0.01, 'the faces move')     # below 0.1 c_s = 2.887 nm/ps
    with pytest.raises(SystemExit):
        flow.check_mach(parser, 2.89, 0.5, 0.01, 'the faces move')


def _three_chains(path):
    """A structure of three chains: SOD1 (P001), a second SOD1 5.5 nm away (P002) and the peptide GRGDSPYS (P003),
    each centred on its place."""
    import numpy as np
    data = os.path.join(EXAMPLES, 'cocomo', 'data')
    lines = []
    for name, segid, shift in (('sod1.pdb', 'P001', (0, 0, 0)), ('sod1.pdb', 'P002', (55, 0, 0)),
                               ('GRGDSPYS.pdb', 'P003', (-50, 0, 0))):
        atoms = [line.rstrip('\n').ljust(76) for line in open(os.path.join(data, name)) if line.startswith('ATOM')]
        xyz = np.array([[float(a[30:38]), float(a[38:46]), float(a[46:54])] for a in atoms])
        xyz = xyz - xyz.mean(axis=0) + np.array(shift)
        lines += [a[:30] + '%8.3f%8.3f%8.3f' % tuple(x) + a[54:72] + segid + '\n' for a, x in zip(atoms, xyz)]
    with open(path, 'w') as out:
        out.writelines(lines)


def test_read_domains(tmp_path):
    """cocomo2.read_domains(): one line per chain, residues counted from 1 inside the chain, converted to the
    numbering of the structure; "-" for a chain without domain, comments; an error for every malformed file."""
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    chains = ['A']*100 + ['B']*150 + ['C']*200
    assert cocomo2.chain_ranges(chains) == [(0, 100), (100, 250), (250, 450)]
    domains = tmp_path/'d.txt'
    domains.write_text('10 12 , 20 23\n2 10\n1 5, 13 34,38 42\n')
    assert cocomo2.read_domains(str(domains), chains) == [(10, 12), (20, 23), (102, 110), (251, 255), (263, 284),
                                                          (288, 292)]
    domains.write_text('# comment\n1 100   # chain A\n\n-\n200 200\n')
    assert cocomo2.read_domains(str(domains), chains) == [(1, 100), (450, 450)]
    for text, message in (('1 10\n2 10\n', 'one line per chain'), ('1 10\n2 151\n-\n', 'not inside chain'),
                          ('1 10\n5 20, 20 30\n-\n', 'overlaps'), ('1 10\n2\n-\n', 'expected pairs'),
                          ('1 10\n2 x\n-\n', 'expected pairs'), ('0 10\n-\n-\n', 'not inside chain')):
        domains.write_text(text)
        with pytest.raises(ValueError, match=message):
            cocomo2.read_domains(str(domains), chains)


def test_read_surfaces(tmp_path):
    """cocomo2.read_surfaces(): one file for the structure, or one per chain with "-" for a chain without folded
    domain, whose residues then cannot be in a domain of exposure()."""
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import numpy as np
    import cocomo2
    chains = ['A']*3 + ['B']*2
    (tmp_path/'all.txt').write_text('1\n2\n3\n4\n5\n')
    (tmp_path/'a.txt').write_text('1\n2\n3\n')
    (tmp_path/'b.txt').write_text('4\n5\n')
    assert list(cocomo2.read_surfaces([str(tmp_path/'all.txt')], chains)) == [1, 2, 3, 4, 5]
    assert list(cocomo2.read_surfaces([str(tmp_path/'a.txt'), str(tmp_path/'b.txt')], chains)) == [1, 2, 3, 4, 5]
    sasa = cocomo2.read_surfaces([str(tmp_path/'a.txt'), '-'], chains)
    assert np.isnan(sasa[3:]).all()
    names = ['ALA']*5
    assert cocomo2.exposure(names, sasa, [(1, 3)])[4] == 1
    with pytest.raises(ValueError, match='no surface'):
        cocomo2.exposure(names, sasa, [(4, 5)])
    for paths, message in (([str(tmp_path/'a.txt')], 'one value per residue'),
                           ([str(tmp_path/'b.txt'), str(tmp_path/'a.txt')], 'chain 1'),
                           ([str(tmp_path/'a.txt')]*3, '3 surface files for 2 chains')):
        with pytest.raises(ValueError, match=message):
            cocomo2.read_surfaces(paths, chains)


@pytest.mark.parametrize('script, options, files', [
    ('diffusion.py', ['--preset', 'smoke', '--box', '16', '--steps', '20', '--report', '10', '--output', 'three'],
     ['three_com.txt', 'three_com_1.txt', 'three_com_2.txt', 'three_com_3.txt']),
    ('kick.py', ['--box', '16.2', '--steps', '5', '--output', 'three.txt'], ['three.txt']),
    ('shear.py', ['--box', '16', '16', '--height', '16', '--steps', '20', '--report', '10', '--output', 'three'],
     ['three_motion_1.txt', 'three_motion_2.txt', 'three_motion_3.txt']),
    ('poiseuille.py', ['--box', '16', '16', '--height', '16', '--steps', '20', '--report', '10', '--output', 'three'],
     ['three_motion_1.txt', 'three_motion_2.txt', 'three_motion_3.txt'])], ids=lambda value: str(value)[:20])
def test_several_chains(tmp_path, script, options, files):
    """The COCOMO2 scripts with a structure of three chains, the folded domains of each from --domains and one
    surface file per chain: each chain has its own elastic network (no bond between chains; SOD1 with 1-108 has
    478 bonds, the second copy with 2-50 and 60-109 fewer, the peptide none), and the files of every chain are
    written."""
    import re
    import numpy as np
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    _three_chains(str(tmp_path/'three.pdb'))
    (tmp_path/'three.domains').write_text('1 108\n2 50, 60 109   # second copy\n-\n')
    surface = os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.surface')
    names, chains, positions = cocomo2.read_beads(str(tmp_path/'three.pdb'))
    pairs = cocomo2.elastic_network(positions, cocomo2.read_domains(str(tmp_path/'three.domains'), chains))
    assert all(chains[i] == chains[j] for i, j, r0 in pairs)
    assert sum(1 for i, j, r0 in pairs if chains[i] == 'P001') == 478
    command = [sys.executable, os.path.join(EXAMPLES, 'cocomo', script), '--platform', 'Reference', '--pdb',
               'three.pdb', '--surface', surface, surface, '-', '--domains', 'three.domains'] + options
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(r'\b%d elastic bonds' % len(pairs), result.stdout), result.stdout
    for name in files:
        assert len(np.loadtxt(tmp_path/name, ndmin=2)) > 0


DOMAIN_SCRIPTS = {
    'diffusion.py': ['--preset', 'smoke', '--box', '10', '--steps', '2', '--report', '1', '--checkpoint', '0'],
    'kick.py': ['--preset', 'sod1', '--box', '9', '--steps', '2'],
    'shear.py': ['--box', '10', '10', '--height', '12', '--steps', '2', '--report', '1', '--profile', '0'],
    'poiseuille.py': ['--box', '10', '10', '--height', '12', '--steps', '2', '--report', '1', '--profile', '0'],
}


@pytest.mark.parametrize('script', sorted(DOMAIN_SCRIPTS))
@pytest.mark.parametrize('options, exposure, network', [
    ([], '1-108', '2-109'),
    (['--domain', '1', '110'], '1-110', '1-110'),
    (['--enm-domain', '1', '110'], '1-108', '1-110'),
    (['--domain', '3', '100', '--enm-domain', '5', '90'], '3-100', '5-90')],
    ids=['defaults', 'domain alone', 'enm-domain alone', 'both'])
def test_domain_rules(tmp_path, script, options, exposure, network):
    """The four COCOMO2 scripts follow the same rules for the domain options on SOD1 (examples/README.md, Folded
    domains in the scripts): the defaults 1-108 and 2-109, --domain alone for both, --enm-domain alone with the
    default exposure."""
    import re
    command = [sys.executable, os.path.join(EXAMPLES, 'cocomo', script), '--platform', 'Reference'] + \
        DOMAIN_SCRIPTS[script] + options
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    found = re.search(r'folded domains ([0-9, -]+|none); elastic network ([0-9, -]+|none)', result.stdout, re.I)
    assert found and (found.group(1), found.group(2)) == (exposure, network), result.stdout


def _opep8():
    sys.path.insert(0, os.path.join(EXAMPLES, 'opep'))
    import opep8
    return opep8


def test_opep8_pair_energies():
    """opep8.py against the three nonbonded forms of OPEP written out here, with the shift of 12-6 at the cutoff and
    the switch of opep and opem between 9 and 10 A; the force against the derivative of the energy."""
    import math
    import openmm as mm
    import openmm.unit as unit
    opep8 = _opep8()

    def expected(form, a, b, r):            # kcal/mol, r in A
        if form == '12-6':
            return a/r**12 - b/r**6 - (a/10**12 - b/10**6)
        if form == 'opep':
            g = 0.7*(a - 0.5)*math.exp(0.4*(a - 0.5))
            v = b*((g/r)**6*math.exp(-2*r) + 0.6563701*(math.tanh(2*(r - a - 0.5)) - 1))
        else:
            v = b*(a/r)**8
        return v*((100 - r**2)**2*(100 + 2*r**2 - 243)/19**3 if r > 9 else 1)

    forms = set()
    for a, b in (('ALA', 'TRP'), ('ARG', 'ASP'), ('DARG', 'DASP'), ('LYS', 'LYS'), ('DSER', 'VAL')):
        form, x, y = opep8.pair_parameters(a, b)
        forms.add(form)
        context = mm.Context(opep8.create_system([a, b], 4.0), mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName('Reference'))
        for r in (3.5, 5.0, 7.0, 9.5, 9.9, 10.5):
            context.setPositions([mm.Vec3(1, 1, 1), mm.Vec3(1 + 0.1*r, 1, 1)])
            state = context.getState(getEnergy=True, getForces=True)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            force = state.getForces()[1][0].value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
            reference = 4.184*expected(form, x, y, r) if r < 10 else 0.0
            derivative = 4.184*10*(expected(form, x, y, r + 1e-5) - expected(form, x, y, r - 1e-5))/2e-5 if r < 10 \
                else 0.0
            assert abs(energy - reference) <= 1e-9*max(1.0, abs(reference)), (a, b, r, energy, reference)
            assert abs(force + derivative) <= 1e-5*max(1.0, abs(derivative)), (a, b, r, force, derivative)
    assert forms == {'12-6', 'opep', 'opem'}
    assert opep8.pair_parameters('DARG', 'DASP')[2] == 1.3 != opep8.pair_parameters('ARG', 'ASP')[2]
    assert opep8.pair_parameters('DSER', 'VAL') == opep8.pair_parameters('SER', 'VAL')


def test_opep8_structure_functions(tmp_path):
    """The functions copied from cocomo2.py into opep8.py, so that it stands alone, give the same results: particles,
    chains, centring, chain ranges and domains (and the same errors); and opep8.py run as a script points to main.py."""
    import numpy as np
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    opep8 = _opep8()
    data = os.path.join(EXAMPLES, 'cocomo', 'data')
    for name in ('sod1.pdb', 'ubiquitin.pdb', 'rlp.pdb', 'GRGDSPYS.pdb'):
        a, b = cocomo2.read_beads(os.path.join(data, name)), opep8.read_beads(os.path.join(data, name))
        assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])
        assert np.array_equal(cocomo2.centred(a[2], 12.0), opep8.centred(b[2], 12.0))
    # three chains of SOD1, with a domains file of three lines
    names, chains, positions = opep8.read_beads(os.path.join(data, 'sod1.pdb'))
    three = tmp_path/'three.pdb'
    opep8.write_beads(str(three), names*3, ['A']*len(names) + ['B']*len(names) + ['C']*len(names),
                      np.concatenate([positions, positions + 3.0, positions + 6.0]), 15.0)
    a, b = cocomo2.read_beads(str(three)), opep8.read_beads(str(three))
    assert a[1] == b[1] and cocomo2.chain_ranges(a[1]) == opep8.chain_ranges(b[1]) == [(0, 110), (110, 220), (220, 330)]
    good = tmp_path/'good.domains'
    good.write_text('1 108   # chain A\n-\n10 20, 30 40\n')
    assert cocomo2.read_domains(str(good), a[1]) == opep8.read_domains(str(good), b[1]) == [
        (1, 108), (230, 240), (250, 260)]
    for text in ('1 108\n-\n', '1 120\n-\n-\n', '10 20, 15 30\n-\n-\n', '1 x\n-\n-\n'):
        bad = tmp_path/'bad.domains'
        bad.write_text(text)
        messages = []
        for module in (cocomo2, opep8):
            with pytest.raises(ValueError) as error:
                module.read_domains(str(bad), a[1])
            messages.append(str(error.value))
        assert messages[0] == messages[1]
    result = subprocess.run([sys.executable, os.path.join(EXAMPLES, 'opep', 'opep8.py')], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode != 0 and 'main.py' in result.stderr


def test_restraints(tmp_path):
    """The restraints of cocomo2.py and opep8.py, the same functions copied: the particles to restrain, from numbers
    and from a file, and the same errors; no energy at the anchor; a particle that has crossed a face of the box is
    pulled back to its anchor through that face (periodicdistance), with energy k d^2/2 and force k d; the restraints
    are the last force of the System, in group RESTRAINT_GROUP for OPEP8, and there are none without particles."""
    import numpy as np
    import openmm as mm
    import openmm.unit as unit
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    opep8 = _opep8()
    numbers = tmp_path/'restrain.txt'
    numbers.write_text('5   # a comment\n\n7\n')
    bad = tmp_path/'bad.txt'
    bad.write_text('1 x\n')
    for module in (cocomo2, opep8):
        assert module.restrained_particles([3, 1], str(numbers), 10) == [0, 2, 4, 6]
        assert module.restrained_particles([], None, 10) == []
    for arguments in (([1, 2, 1], None, 10), ([0, 11], None, 10), ([5], str(numbers), 10), ([], str(bad), 10)):
        messages = []
        for module in (cocomo2, opep8):
            with pytest.raises(ValueError) as error:
                module.restrained_particles(*arguments)
            messages.append(str(error.value))
        assert messages[0] == messages[1]
    box, k, d = 5.0, 2000.0, 0.03
    anchors = np.array([[0.02, 2.5, 2.5], [2.5, 2.5, 2.5]])
    for module in (cocomo2, opep8):
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
        system.addParticle(100.0)
        system.addParticle(100.0)
        system.addForce(module.restraint_force([0], anchors, k))
        context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('Reference'))
        context.setPositions(anchors)
        assert context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == 0
        context.setPositions([[box + 0.02 - d, 2.5, 2.5], [2.5, 2.5, 2.5]])   # d below the anchor, across x = 0
        state = context.getState(getEnergy=True, getForces=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
        assert abs(energy - 0.5*k*d**2) < 1e-9
        assert np.allclose(forces, [[k*d, 0, 0], [0, 0, 0]], rtol=0, atol=1e-8)
        with pytest.raises(ValueError):
            module.restraint_force([0], anchors, 0.0)
    positions = np.array([[2.0, 2.0, 2.0], [2.38, 2.0, 2.0], [2.76, 2.0, 2.0]])
    system = opep8.create_system(['GLY', 'ALA', 'DLYS'], box, [(0, 1), (1, 2)], restrained=[1], positions=positions)
    last = system.getForce(system.getNumForces() - 1)
    assert isinstance(last, mm.CustomExternalForce) and last.getForceGroup() == opep8.RESTRAINT_GROUP == 4
    assert [force.getForceGroup() for force in system.getForces()] == [0, 1, 2, 4]
    system = cocomo2.create_system(['GLY', 'ALA', 'LYS'], ['A']*3, box, restrained=[1], positions=positions)
    assert isinstance(system.getForce(system.getNumForces() - 1), mm.CustomExternalForce)
    for system in (opep8.create_system(['GLY', 'ALA', 'DLYS'], box, [(0, 1), (1, 2)]),
                   cocomo2.create_system(['GLY', 'ALA', 'LYS'], ['A']*3, box)):
        assert not any(isinstance(force, mm.CustomExternalForce) for force in system.getForces())


def test_structure_files(tmp_path, capsys):
    """All-atom and coarse-grained structures in cocomo2.py and opep8.py: alpha_carbon_beads() keeps the CA of
    every residue of 1UBQ; read_beads() of both models stops, with the same message, at an all-atom file and at two
    chains with the same identifier one after the other, and accepts records without residue numbers; the all-atom
    readers stop at a residue that comes back; write_beads() writes a REMARK with the model, read_beads() of the other
    model warns about it and reads the same positions, and an export that would not be read back is an error."""
    import numpy as np
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    opep8 = _opep8()
    ubq = os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb')
    names, chains, positions = cocomo2.alpha_carbon_beads(ubq)
    ca = [line for line in open(ubq) if line.startswith('ATOM') and line[12:16] == ' CA ']
    assert len(names) == 76 and names == [line[17:20] for line in ca] and set(chains) == {'A'}
    assert np.allclose(positions, [[0.1*float(line[i:i + 8]) for i in (30, 38, 46)] for line in ca], rtol=0, atol=1e-12)
    def same_error(path, *phrases):
        messages = []
        for module in (cocomo2, opep8):
            with pytest.raises(ValueError) as error:
                module.read_beads(str(path))
            messages.append(str(error.value))
        assert messages[0] == messages[1] and all(phrase in messages[0] for phrase in phrases), messages
    same_error(ubq, 'residue MET 1 of chain A has more than one record', '--all-atom')
    twice = tmp_path/'twice.pdb'                        # two copies of a peptide, both chain A, one after the other
    record = 'ATOM  %5d  CA  %3s A%4s    %8.3f%8.3f%8.3f  1.00  0.00           C\n'
    twice.write_text(''.join(record % (i + 1, 'GLY', 1 + i % 3, i, 0, 0) for i in range(6)))
    same_error(twice, 'residue GLY 1 of chain A comes back')
    blank = tmp_path/'blank.pdb'                        # no residue numbers: nothing to check
    blank.write_text(''.join(record % (i + 1, 'GLY', '', i, 0, 0) for i in range(6)))
    assert cocomo2.read_beads(str(blank))[0] == opep8.read_beads(str(blank))[0] == ['GLY']*6
    atoms = tmp_path/'atoms.pdb'                        # all-atom: residue 1 of chain A again after residue 2
    atoms.write_text(''.join('ATOM  %5d  CA  GLY A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n' % (
        i + 1, number, i, 0, 0) for i, number in enumerate((1, 2, 1))))
    for reader in (cocomo2.alpha_carbon_beads, opep8.side_chain_beads):
        with pytest.raises(ValueError, match='comes back after other residues'):
            reader(str(atoms))
    capsys.readouterr()
    for writer, reader, other in ((cocomo2, opep8, 'COCOMO2'), (opep8, cocomo2, 'OPEP8')):
        path = tmp_path/('beads_%s.pdb' % other)
        writer.write_beads(str(path), names, chains, positions, 10.0)
        assert open(path).readline().startswith('REMARK   1 openmm-lbm beads: %s, ' % other)
        assert writer.read_beads(str(path))[0] == names and 'Warning' not in capsys.readouterr().err
        read = reader.read_beads(str(path))
        assert 'Warning: %s holds the beads of %s' % (path, other) in capsys.readouterr().err
        assert read[0] == names and np.allclose(read[2], positions, rtol=0, atol=1e-4)
    for module in (cocomo2, opep8):
        with pytest.raises(ValueError, match='the same segment identifier'):
            module.write_beads(str(tmp_path/'x.pdb'), ['GLY']*2, ['PROT1', 'PROT2'], np.zeros((2, 3)))
        with pytest.raises(ValueError, match='at most 9999'):
            module.write_beads(str(tmp_path/'x.pdb'), ['GLY']*10000, ['A']*10000, np.zeros((10000, 3)))


def test_structure_options(tmp_path):
    """--all-atom in the COCOMO2 scripts (beads at the alpha carbons) and --write-beads in diffusion.py; an all-atom
    file given to --pdb stops the script with a pointer to --all-atom; a file of beads written by one model and read
    by the other gives a warning."""
    ubq = os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb')
    def run(script, arguments):
        return subprocess.run([sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference'] + arguments,
                              cwd=tmp_path, capture_output=True, text=True, timeout=600)
    diffusion = ['--preset', 'smoke', '--box', '10', '--steps', '10', '--report', '10']
    result = run('cocomo/diffusion.py', diffusion + ['--all-atom', ubq, '--write-beads', 'ubq.pdb'])
    assert result.returncode == 0, result.stdout + result.stderr
    assert '1ubq.pdb: 76 beads in 1 chain; folded domains none' in result.stdout
    assert (tmp_path/'ubq.pdb').read_text().startswith('REMARK   1 openmm-lbm beads: COCOMO2, alpha carbons')
    result = run('cocomo/diffusion.py', diffusion + ['--pdb', ubq])
    assert result.returncode != 0 and 'more than one record' in result.stderr and '--all-atom' in result.stderr
    result = run('opep/main.py', ['--pdb', 'ubq.pdb', '--box', '10', '--steps', '10', '--report', '10'])
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'Warning: ubq.pdb holds the beads of COCOMO2' in result.stderr
    result = run('cocomo/kick.py', ['--all-atom', ubq, '--nodes', '24', '--steps', '5', '--output', 'kick.txt'])
    assert result.returncode == 0 and '1ubq.pdb: 76 beads' in result.stdout, result.stdout + result.stderr
    result = run('cocomo/shear.py', ['--box', '10', '10', '--height', '12', '--steps', '10', '--report', '10',
                                     '--all-atom', ubq, '--domain', '1', '72', '--surface',
                                     os.path.join(EXAMPLES, 'cocomo', 'data', 'ubiquitin.surface')])
    assert result.returncode == 0 and '1ubq.pdb: 76 beads in 1 chain(s); folded domains 1-72' in result.stdout, \
        result.stdout + result.stderr


def test_reference_structure(tmp_path):
    """The reference structure in cocomo2.py and opep8.py, the same functions copied: read_reference() places the
    particles of 1UBQ as the model does, also with the names of CHARMM and GROMACS for the C-terminal oxygens and
    CD1 of ILE; it stops, with the same message in both models, at a coarse-grained file, at other chains, at another
    sequence, at a missing heavy atom (also when a terminal oxygen is added in its place), at an atom that the residue
    does not have, at a domain outside one chain and without domains;
    residue_surfaces() gives the surfaces of surface.py, of each chain alone, and NaN for a chain without folded
    domain; domain_rmsd() is zero for a moved and rotated copy, not for its mirror image, and the exact value for a
    scaled copy."""
    import inspect
    import math
    import numpy as np
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    import surface
    opep8 = _opep8()
    for name in ('read_residues', 'read_reference', 'check_reference', 'check_domains', 'domain_rmsd'):
        assert inspect.getsource(getattr(cocomo2, name)) == inspect.getsource(getattr(opep8, name)), name
    assert cocomo2.HEAVY_ATOMS == opep8.HEAVY_ATOMS and cocomo2.TERMINAL_OXYGENS == opep8.TERMINAL_OXYGENS
    ubq = os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb')
    names, chains, alpha = cocomo2.alpha_carbon_beads(ubq)
    atoms = [line for line in open(ubq) if line.startswith('ATOM')]
    def renamed(path, names):
        """1UBQ with the atoms renamed: names maps (residue name, atom name) to the new atom name; of the GLY, only
        the last residue, 76."""
        path.write_text(''.join(line[:12] + '%-4s' % (' ' + names[(line[17:20], line[12:16].strip())])
                                + line[16:] if (line[17:20], line[12:16].strip()) in names and
                                (line[17:20] != 'GLY' or line[22:26] == '  76') else line for line in atoms))
        return str(path)
    charmm = renamed(tmp_path/'charmm.pdb', {('ILE', 'CD1'): 'CD', ('GLY', 'O'): 'OT1', ('GLY', 'OXT'): 'OT2'})
    gromacs = renamed(tmp_path/'gromacs.pdb', {('GLY', 'O'): 'OC1', ('GLY', 'OXT'): 'OC2'})
    for module, beads in ((cocomo2, alpha), (opep8, opep8.side_chain_beads(ubq)[2])):
        for path in (ubq, charmm, gromacs):
            reference, residues = module.read_reference(path, names, chains, [(1, 72)])
            assert np.array_equal(reference, beads) and len(residues) == 76, path
    assert open(charmm).read().count(' CD  ILE') == 7 and ' OT2 GLY A  76' in open(charmm).read()
    # The surfaces: those of surface.py; with two chains, each alone, and none for a chain without folded domain.
    areas = surface.residue_areas(ubq)[0]
    assert np.array_equal(cocomo2.residue_surfaces(cocomo2.read_residues(ubq), [(1, 72)]), areas)
    two = tmp_path/'two.pdb'                             # chain B: chain A moved by 1 nm, the two in contact
    two.write_text(''.join(atoms) + ''.join(line[:21] + 'B' + line[22:30] + '%8.3f' % (float(line[30:38]) + 10.0) +
                                            line[38:] for line in atoms))
    both = cocomo2.residue_surfaces(cocomo2.read_residues(str(two)), [(1, 72), (77, 148)])
    assert np.array_equal(both[:76], areas) and np.allclose(both[76:], areas, rtol=0, atol=0.01)
    assert surface.residue_areas(str(two))[0][:76].sum() < areas.sum() - 5.0     # together they would hide 5 nm^2
    one = cocomo2.residue_surfaces(cocomo2.read_residues(str(two)), [(1, 72)])
    assert np.array_equal(one[:76], areas) and np.isnan(one[76:]).all()
    # The errors, the same in both models.
    def same_error(path, phrase, domains=((1, 72),), structure=(names, chains)):
        messages = []
        for module in (cocomo2, opep8):
            with pytest.raises(ValueError) as error:
                module.read_reference(str(path), *structure, list(domains))
            messages.append(str(error.value))
        assert messages[0] == messages[1] and phrase in messages[0], messages
    beads = tmp_path/'beads.pdb'
    cocomo2.write_beads(str(beads), names, chains, alpha)
    same_error(beads, 'one record per residue')
    chain = tmp_path/'chain.pdb'
    chain.write_text(''.join(line[:21] + 'B' + line[22:] for line in atoms))
    same_error(chain, "chain 1 is 'B' with 76 residues, and in the structure 'A' with 76")
    same_error(two, 'holds 2 chain(s) and the structure 1')
    mutant = tmp_path/'mutant.pdb'
    mutant.write_text(''.join(line.replace('ILE A   3', 'VAL A   3') for line in atoms))
    same_error(mutant, 'residue VAL 3 of chain A is ILE in the structure (its residue 3)')
    incomplete = tmp_path/'incomplete.pdb'
    incomplete.write_text(''.join(line for line in atoms if line[12:26] != ' NZ  LYS A   6'))
    same_error(incomplete, 'residue LYS 6 of chain A lacks the heavy atoms NZ')
    oxt = [line for line in atoms if line[12:26] == ' O   LYS A   6'][0]
    incomplete.write_text(''.join(line + (oxt.replace(' O   LYS', ' OXT LYS') if line == oxt else '')
                                  for line in atoms if line[12:26] != ' NZ  LYS A   6'))
    same_error(incomplete, 'residue LYS 6 of chain A lacks the heavy atoms NZ')     # 9 heavy atoms, OXT for NZ
    extra = tmp_path/'extra.pdb'
    glycine = [line for line in atoms if line[12:26] == ' CA  GLY A  10'][0]
    extra.write_text(''.join(line + (glycine.replace(' CA  GLY', ' CB  GLY') if line == glycine else '')
                             for line in atoms))
    same_error(extra, 'residue GLY 10 of chain A has atoms that GLY does not have, CB')
    same_error(ubq, 'the folded domain 1-80 does not lie inside one chain', [(1, 72), (1, 80)])
    same_error(two, 'the folded domain 70-80 does not lie inside one chain', [(70, 80)], (names*2, ['A']*76 + ['B']*76))
    same_error(ubq, 'there are none', [])
    # The RMSD after superposition.
    x = alpha[:72]
    angle = 0.7
    rotation = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    moved = x @ rotation.T + [1.0, -2.0, 3.0]
    mirror = x*[-1, 1, 1]
    centre = x.mean(axis=0)
    scaled = centre + 1.01*(x - centre)
    for module in (cocomo2, opep8):
        assert module.domain_rmsd(moved, x, [(1, 72)])[0] < 1e-12
        assert module.domain_rmsd(mirror, x, [(1, 72)])[0] > 0.3
        exact = 0.01*math.sqrt(((x - centre)**2).sum(axis=1).mean())
        assert abs(module.domain_rmsd(scaled, x, [(1, 72)])[0] - exact) < 1e-12


REFERENCE_RUNS = [
    # script, arguments, model
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--box', '10'], 'cocomo2'),
    ('cocomo/kick.py', ['--nodes', '24'], 'cocomo2'),
    ('cocomo/shear.py', ['--box', '10', '10', '--height', '12'], 'cocomo2'),
    ('cocomo/poiseuille.py', ['--box', '10', '10', '--height', '12'], 'cocomo2'),
    ('opep/main.py', ['--box', '10'], 'opep8'),
]


@pytest.mark.parametrize('script,arguments,model', REFERENCE_RUNS, ids=[run[0] for run in REFERENCE_RUNS])
def test_reference_options(tmp_path, monkeypatch, script, arguments, model):
    """--reference in the four COCOMO2 scripts and in opep/main.py, on the System that the script builds: the
    elastic network takes its distances from the reference, 1UBQ, with the particles placed as the model places them,
    and in COCOMO2 the exposure takes the surfaces of its atoms, as surface.py; both are the same whether the run starts
    from the particles of COCOMO2 or of OPEP8; with --surface too, the exposure takes the surfaces of --surface.
    Without --reference the network follows the starting structure, as before.  --reference without folded domains
    and a reference with other residues stop the script."""
    import runpy
    import numpy as np
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    import surface
    opep8 = _opep8()
    module = {'cocomo2': cocomo2, 'opep8': opep8}[model]
    ubq = os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb')
    names, chains, alpha = cocomo2.alpha_carbon_beads(ubq)
    side = opep8.side_chain_beads(ubq)[2]
    cocomo2.write_beads(str(tmp_path/'alpha.pdb'), names, chains, alpha)
    opep8.write_beads(str(tmp_path/'side.pdb'), names, chains, side)
    areas = surface.residue_areas(ubq)[0]
    np.savetxt(str(tmp_path/'ubq.surface'), areas, fmt='%.3f')
    monkeypatch.chdir(tmp_path)

    class Built(Exception):
        pass

    def build(extra):
        """The arguments of create_system() when the script runs with arguments + extra."""
        captured = []
        def create_system(*values, **options):
            captured.append(values)
            raise Built
        monkeypatch.setattr(module, 'create_system', create_system)
        monkeypatch.setattr(sys, 'argv', [script, '--platform', 'Reference'] + arguments + extra)
        with pytest.raises(Built):
            runpy.run_path(os.path.join(EXAMPLES, script), run_name='__main__')
        return captured[0]
    domain = ['--domain', '1', '72']
    reference = cocomo2.alpha_carbon_beads(ubq)[2] if model == 'cocomo2' else side
    expected = module.elastic_network(reference, [(1, 72)])
    for start in ('alpha.pdb', 'side.pdb'):
        values = build(['--pdb', start, '--reference', ubq] + domain)
        pairs = values[4] if model == 'cocomo2' else values[3]
        assert pairs == expected, start
        if model == 'cocomo2':
            assert np.array_equal(values[3], cocomo2.exposure(names, areas, [(1, 72)]))
    other = {'cocomo2': 'side.pdb', 'opep8': 'alpha.pdb'}[model]   # the particles of the other model
    values = build(['--pdb', other] + domain + (['--surface', 'ubq.surface'] if model == 'cocomo2' else []))
    pairs = values[4] if model == 'cocomo2' else values[3]
    before = module.elastic_network(module.read_beads(other)[2], [(1, 72)])
    assert [pair[:2] for pair in pairs] == [pair[:2] for pair in before] != [pair[:2] for pair in expected]
    assert np.allclose([pair[2] for pair in pairs], [pair[2] for pair in before], rtol=0, atol=1e-12)
    if model == 'cocomo2':
        values = build(['--pdb', 'side.pdb', '--reference', ubq, '--surface', 'ubq.surface'] + domain)
        assert values[4] == expected
        assert np.array_equal(values[3], cocomo2.exposure(names, np.loadtxt('ubq.surface'), [(1, 72)]))
        assert not np.array_equal(values[3], cocomo2.exposure(names, areas, [(1, 72)]))   # rounded to 0.001 nm^2
    for extra, phrase in ((['--pdb', 'side.pdb', '--reference', ubq], 'there are none'),
                          (['--pdb', os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.pdb'), '--reference', ubq,
                            '--domain', '1', '108'], 'the reference must hold the chains of the structure')):
        monkeypatch.setattr(sys, 'argv', [script, '--platform', 'Reference'] + arguments + extra)
        with pytest.raises(ValueError, match=phrase):
            runpy.run_path(os.path.join(EXAMPLES, script), run_name='__main__')


def test_structure_checks(tmp_path):
    """The checks of the structures and of the domains, with or without --reference: an all-atom reader stops at a
    file with one record per residue, in both models and in the scripts; OPEP8 leaves the C-terminal oxygens of
    CHARMM (OT1, OT2) and GROMACS (OC1, OC2) out of the side chain, as OXT; a folded domain beyond the structure or
    across two chains stops folded_domains() and the five scripts."""
    import numpy as np
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    opep8 = _opep8()
    ubq = os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb')
    names, chains, alpha = cocomo2.alpha_carbon_beads(ubq)
    beads = tmp_path/'beads.pdb'
    cocomo2.write_beads(str(beads), names, chains, alpha)
    for reader in (cocomo2.alpha_carbon_beads, opep8.side_chain_beads):
        with pytest.raises(ValueError, match='one record per residue: it is not an all-atom file .* --pdb'):
            reader(str(beads))
    # The C-terminal oxygens of residue 72 of 1UBQ, cut after it: O and OXT, OT1 and OT2, OC1 and OC2.
    atoms = [line for line in open(ubq) if line.startswith('ATOM') and int(line[22:26]) <= 72]
    oxygen = [line for line in atoms if line[12:26] == ' O   ARG A  72'][0]
    second = oxygen[:12] + ' OXT' + oxygen[16:30] + '%8.3f' % (float(oxygen[30:38]) + 1.2) + oxygen[38:]
    particles = []
    for first, other in (('O', 'OXT'), ('OT1', 'OT2'), ('OC1', 'OC2')):
        path = tmp_path/('end_%s.pdb' % other)
        path.write_text(''.join(atoms).replace(oxygen, oxygen.replace(' O   ARG', ' %-3s ARG' % first) +
                                               second.replace(' OXT ARG', ' %-3s ARG' % other)))
        particles.append(opep8.side_chain_beads(str(path))[2])
    assert np.array_equal(particles[0], particles[1]) and np.array_equal(particles[0], particles[2])
    assert np.array_equal(particles[0], opep8.side_chain_beads(ubq)[2][:72])
    # The domains.
    two = ['A']*76 + ['B']*76
    for domain, structure in (((1, 80), chains), ((70, 80), two), ((0, 5), chains)):
        with pytest.raises(ValueError, match='does not lie inside one chain'):
            cocomo2.folded_domains(structure, domain=domain)
        with pytest.raises(ValueError, match='does not lie inside one chain'):
            cocomo2.folded_domains(structure, domain=(1, 70), enm_domain=domain)
    assert cocomo2.folded_domains(two, domain=(77, 152)) == ([(77, 152)], [(77, 152)])
    surface = os.path.join(EXAMPLES, 'cocomo', 'data', 'ubiquitin.surface')
    for script, arguments in (
            ('cocomo/diffusion.py', ['--preset', 'smoke', '--box', '10', '--steps', '10', '--report', '10',
                                     '--surface', surface]),
            ('cocomo/kick.py', ['--nodes', '24', '--steps', '5', '--surface', surface]),
            ('cocomo/shear.py', ['--box', '10', '10', '--height', '12', '--steps', '10', '--report', '10',
                                 '--surface', surface]),
            ('cocomo/poiseuille.py', ['--box', '10', '10', '--height', '12', '--steps', '10', '--report', '10',
                                      '--surface', surface]),
            ('opep/main.py', ['--box', '10', '--steps', '10', '--report', '10'])):
        command = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference'] + arguments
        result = subprocess.run(command + ['--all-atom', ubq, '--domain', '1', '80'], cwd=tmp_path,
                                capture_output=True, text=True, timeout=600)
        assert result.returncode != 0 and 'the folded domain 1-80 does not lie inside one chain' in result.stderr, \
            script + result.stderr[-500:]
        result = subprocess.run(command + ['--all-atom', str(beads), '--domain', '1', '72'], cwd=tmp_path,
                                capture_output=True, text=True, timeout=600)
        assert result.returncode != 0 and 'one record per residue' in result.stderr, script + result.stderr[-500:]


RESTART_RUNS = [
    # script, arguments, the starting structure (the particles of the other model)
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--box', '10'], 'side.pdb'),
    ('cocomo/shear.py', ['--box', '10', '10', '--height', '12'], 'side.pdb'),
    ('cocomo/poiseuille.py', ['--box', '10', '10', '--height', '12'], 'side.pdb'),
    ('opep/main.py', ['--preset', 'smoke'], 'alpha.pdb'),
]


@pytest.mark.parametrize('script,arguments,start', RESTART_RUNS, ids=[run[0] for run in RESTART_RUNS])
def test_restart_inputs(tmp_path, script, arguments, start):
    """<prefix>_inputs.json in diffusion.py, shear.py, poiseuille.py and opep/main.py: a run records the SHA-256 of
    its input files, of its System and of its integrator; a restart with the same options and files continues, one
    with another restraint (the same files, another System), with another time step (the same System, another
    integrator) or with a changed reference stops, and one without the record warns; check_inputs() is the same code
    in the three scripts that have it."""
    import ast
    import json
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    opep8 = _opep8()
    ubq = os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb')
    names, chains, alpha = cocomo2.alpha_carbon_beads(ubq)
    cocomo2.write_beads(str(tmp_path/'alpha.pdb'), names, chains, alpha)
    opep8.write_beads(str(tmp_path/'side.pdb'), names, chains, opep8.side_chain_beads(ubq)[2])
    reference = open(ubq).read()
    (tmp_path/'ref.pdb').write_text(reference)
    command = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference', '--report', '10',
               '--checkpoint', '10', '--output', 'run', '--pdb', start, '--reference', 'ref.pdb', '--domain', '1',
               '72'] + arguments
    def run(extra):
        return subprocess.run(command + extra, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    result = run(['--steps', '10'])
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads((tmp_path/'run_inputs.json').read_text())
    assert [entry[:2] for entry in record['files']] == [['--pdb', start], ['--reference', 'ref.pdb']]
    assert len(record['system']) == len(record['integrator']) == 64
    result = run(['--steps', '20', '--restart'])
    assert result.returncode == 0 and 'Restarted from run.chk at step 10' in result.stdout, result.stderr
    result = run(['--steps', '30', '--restart', '--restrain', '3'])
    assert result.returncode != 0 and 'the System of the restart differs from that of the run' in result.stderr
    result = run(['--steps', '30', '--restart', '--dt', '0.005'])
    assert result.returncode != 0 and 'the integrator of the restart differs from that of the run' in result.stderr, \
        result.stderr
    (tmp_path/'ref.pdb').write_text(reference.replace('  27.340  24.430   2.614', '  27.341  24.430   2.614'))
    result = run(['--steps', '30', '--restart'])
    assert result.returncode != 0 and '--reference ref.pdb changed' in result.stderr, result.stderr
    (tmp_path/'ref.pdb').write_text(reference)
    (tmp_path/'run_inputs.json').unlink()
    result = run(['--steps', '30', '--restart'])
    assert result.returncode == 0 and 'run_inputs.json is missing' in result.stderr, result.stderr
    sources = set()
    for name in ('cocomo/diffusion.py', 'cocomo/shear.py', 'opep/main.py'):
        text = open(os.path.join(EXAMPLES, name)).read()
        function = [node for node in ast.parse(text).body if getattr(node, 'name', '') == 'check_inputs'][0]
        sources.add(ast.get_source_segment(text, function))
    assert len(sources) == 1


@pytest.mark.parametrize('script', ['cocomo/diffusion.py', 'opep/main.py'])
def test_restart_inputs_no_lb(tmp_path, script):
    """With --no-lb the temperature, the friction and the seed of the Langevin dynamics are in the integrator, not in
    the System: a restart with another temperature or friction stops at the integrator; one with the same options
    continues; a record without the integrator, from an earlier version of the scripts, gives a warning."""
    import json
    preset = ['--preset', 'smoke'] + (['--box', '10'] if script == 'cocomo/diffusion.py' else [])
    command = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference', '--no-lb', '--report', '10',
               '--checkpoint', '10', '--output', 'run'] + preset
    def run(extra):
        return subprocess.run(command + extra, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    result = run(['--steps', '10'])
    assert result.returncode == 0, result.stdout + result.stderr
    for extra in (['--temperature', '305'], ['--friction', '20']):
        result = run(['--steps', '20', '--restart'] + extra)
        assert result.returncode != 0 and 'the integrator of the restart differs' in result.stderr, result.stderr
    result = run(['--steps', '20', '--restart'])
    assert result.returncode == 0 and 'Restarted from run.chk at step 10' in result.stdout, result.stderr
    record = json.loads((tmp_path/'run_inputs.json').read_text())
    del record['integrator']
    (tmp_path/'run_inputs.json').write_text(json.dumps(record))
    result = run(['--steps', '20', '--restart', '--temperature', '305'])
    assert result.returncode == 0 and 'does not record the integrator' in result.stderr, result.stderr


RESTRAINT_RUNS = [
    # script, arguments, the word of the summary line
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--box', '10', '--steps', '200', '--report', '100'], 'beads'),
    ('cocomo/kick.py', ['--preset', 'peptide', '--nodes', '24', '--steps', '5', '--output', 'run.txt'], 'beads'),
    ('cocomo/shear.py', ['--box', '10', '10', '--height', '12', '--steps', '20', '--report', '10'], 'beads'),
    ('cocomo/poiseuille.py', ['--box', '10', '10', '--height', '12', '--steps', '20', '--report', '10'], 'beads'),
    ('opep/main.py', ['--preset', 'smoke', '--steps', '200', '--report', '100', '--drag', 'Centered'], 'particles'),
]


@pytest.mark.parametrize('script,arguments,word', RESTRAINT_RUNS, ids=[run[0] for run in RESTRAINT_RUNS])
def test_restraint_options(tmp_path, script, arguments, word):
    """--restrain, --restrain-file and --restrain-k in the four COCOMO2 scripts and in opep/main.py: the summary line,
    an error for a particle outside the structure; with diffusion.py and opep/main.py (centred drag, the LBMForce last)
    a stiff restraint keeps the particles within 0.05 nm of their anchors, the starting positions of the structure
    centred in the box, through the minimization and 200 steps (sqrt(kB T/k) = 0.005 nm along each axis); wrong
    anchors would pull them away."""
    import numpy as np
    import openmm as mm
    path = os.path.join(EXAMPLES, script)
    (tmp_path/'more.txt').write_text('# from a file\n5\n')
    def run(extra):
        return subprocess.run([sys.executable, path, '--platform', 'Reference'] + arguments + extra, cwd=tmp_path,
                              capture_output=True, text=True, timeout=600)
    result = run(['--restrain', '2', '1', '--restrain-file', 'more.txt', '--restrain-k', '1e5'])
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'Restraints: 3 %s (1 2 5) held at their starting positions, k 100000 kJ/mol/nm^2' % word in result.stdout
    result = run(['--restrain', '1', '100000'])
    assert result.returncode != 0 and 'outside the structure' in result.stderr
    if script == 'cocomo/diffusion.py':
        sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
        import cocomo2
        anchors = cocomo2.centred(cocomo2.read_beads(os.path.join(EXAMPLES, 'cocomo', 'data', 'sod1.pdb'))[2], 10.0)
        final = tmp_path/'smoke_lb_on_final.xml'
    elif script == 'opep/main.py':
        opep8 = _opep8()
        anchors = opep8.centred(opep8.side_chain_beads(os.path.join(EXAMPLES, 'opep', 'data', '1ubq.pdb'))[2], 10.0)
        final = tmp_path/'smoke_lb_on_centered_final.xml'
    else:
        return
    positions = mm.XmlSerializer.deserialize(final.read_text()).getPositions(asNumpy=True)._value
    shift = positions[[0, 1, 4]] - anchors[[0, 1, 4]]
    shift -= 10.0*np.round(shift/10.0)
    assert np.all(np.linalg.norm(shift, axis=1) < 0.05), shift


def test_opep8_topology(tmp_path):
    """opep8.py: particles from an all-atom file, types, chain bonds, elastic network and exclusions."""
    import numpy as np
    opep8 = _opep8()
    pdb = tmp_path/'three.pdb'
    pdb.write_text(_pdb([('GLY', 1, ' N  ', 'N', 0, 0, 0), ('GLY', 1, ' CA ', 'C', 1, 0, 0),
                         ('GLY', 1, ' C  ', 'C', 2, 0, 0), ('LYS', 2, ' CA ', 'C', 4, 0, 0),
                         ('LYS', 2, ' CB ', 'C', 4, 2, 0), ('LYS', 2, ' CG ', 'C', 4, 4, 0),
                         ('LYS', 2, ' HG2', 'H', 9, 9, 9), ('LYS', 2, ' O  ', 'O', 5, 0, 0),
                         ('ASP', 3, ' CA ', 'C', 7, 0, 0), ('ASP', 3, ' CB ', 'C', 7, 3, 0),
                         ('ASP', 3, ' OXT', 'O', 9, 9, 9)]))
    names, chains, positions = opep8.side_chain_beads(str(pdb))
    assert names == ['GLY', 'LYS', 'ASP'] and chains == ['A']*3
    assert np.allclose(positions, [[0.1, 0, 0], [0.4, 0.3, 0], [0.7, 0.3, 0]])
    # two chains, MGKDA and SL; folded domains 2-3 and 4-5
    names = ['MET', 'GLY', 'LYS', 'ASP', 'ALA', 'SER', 'LEU']
    chains = ['A']*5 + ['B']*2
    domains = [(2, 3), (4, 5)]
    assert opep8.residue_types(names, domains) == ['DMET', 'GLY', 'LYS', 'ASP', 'ALA', 'DSER', 'DLEU']
    bonds = opep8.chain_bonds(chains, domains)
    assert bonds == [(0, 1), (2, 3), (5, 6)]
    positions = np.array([[0.5*i, 0, 0] for i in range(7)])
    pairs = opep8.elastic_network(positions, domains)
    assert [(i, j) for i, j, r0 in pairs] == [(1, 2), (3, 4)] and np.allclose([r0 for i, j, r0 in pairs], 0.5)
    system = opep8.create_system(opep8.residue_types(names, domains), 5.0, bonds, pairs)
    nonbonded = [f for f in system.getForces() if f.getForceGroup() == 2][0]
    assert sorted(tuple(nonbonded.getExclusionParticles(k)) for k in range(nonbonded.getNumExclusions())) == \
        [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6)]
    assert abs(system.getParticleMass(1)._value - 55.04) < 0.01 and abs(system.getParticleMass(0)._value - 75.21) < 0.01


# Rectangular boxes: --box with one side or three in opep/main.py, cocomo/diffusion.py and cocomo/kick.py.

BOX_FUNCTIONS = ('box_sides', 'lattice_nodes', 'box_vectors', 'box_text', 'grid_text', 'periodic_image_warnings',
                 'centred')


def test_box_functions(tmp_path):
    """The box functions of cocomo2.py and opep8.py: the same code in both; one side or three, finite and positive;
    each side a whole number of lattice spacings, checked alone, within a relative 1e-9, with the nearest valid sides
    in the error; the printed text of a cubic box as before; the box vectors; CRYST1 with three sides, read back; the
    warnings on the periodic images."""
    import inspect
    import numpy as np
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import cocomo2
    opep8 = _opep8()
    for name in BOX_FUNCTIONS:
        assert inspect.getsource(getattr(cocomo2, name)) == inspect.getsource(getattr(opep8, name)), name
    sides = cocomo2.box_sides
    assert sides(20).tolist() == sides([20]).tolist() == sides([20, 20, 20]).tolist() == [20.0]*3
    assert sides((10, 11, 12.5)).tolist() == [10.0, 11.0, 12.5]
    for box, phrase in (([], 'not 0 values'), ([10, 10], 'not 2 values'), ([10, 10, 10, 10], 'not 4 values'),
                        (0, 'finite and positive'), ([10, -1, 10], 'finite and positive'),
                        ([10, 10, float('nan')], 'finite and positive'), ([float('inf')], 'finite and positive'),
                        (None, 'not given')):
        with pytest.raises(ValueError, match=phrase):
            sides(box)
    nodes = cocomo2.lattice_nodes
    assert nodes(20, 0.5) == [40, 40, 40] and nodes((20, 20, 40), 0.5) == [40, 40, 80]
    assert nodes((9, 9.6, 10.2), 0.3) == [30, 32, 34]
    assert nodes((30 + 1e-8, 30, 30), 0.5) == [60, 60, 60]          # within a relative 1e-9
    for box, phrase in (((30 + 1e-7, 30, 30), 'along x, 30 nm'), ((20, 20.2, 20), 'along y, 20.2 nm'),
                        ((20, 20, 30.2), 'the nearest valid sides are 30 and 30.5 nm'),
                        ((0.2, 1, 1), 'along x, 0.2 nm, .* the nearest valid sides are 0.5 and 1 nm')):
        with pytest.raises(ValueError, match=phrase):
            nodes(box, 0.5)
    assert cocomo2.box_text(20) == '20 nm' and cocomo2.box_text(9, '%.1f') == '9.0 nm'
    assert cocomo2.box_text((20, 20, 40)) == '20 x 20 x 40 nm'
    assert cocomo2.grid_text([40]*3) == '40^3' and cocomo2.grid_text([40, 40, 80]) == '40 x 40 x 80'
    a, b, c = cocomo2.box_vectors((1, 2, 3))
    assert [list(v) for v in (a, b, c)] == [[1, 0, 0], [0, 2, 0], [0, 0, 3]]
    positions = np.array([[0.0, 0, 0], [1, 2, 3]])
    assert np.allclose(cocomo2.centred(positions, (10, 20, 30)).mean(axis=0), [5, 10, 15])
    assert np.array_equal(cocomo2.centred(positions, 10), cocomo2.centred(positions, (10, 10, 10)))
    names, chains = ['ALA', 'GLY', 'LYS'], ['A']*3
    for module in (cocomo2, opep8):
        path = str(tmp_path/(module.__name__ + '.pdb'))
        module.write_beads(path, names, chains, positions[[0, 1, 1]], (20, 21.5, 40))
        lines = open(path).read().splitlines()
        assert lines[1] == 'CRYST1  200.000  215.000  400.000  90.00  90.00  90.00 P 1           1'
        assert module.read_beads(path)[:2] == (names, chains)
        assert np.allclose(module.read_beads(path)[2], positions[[0, 1, 1]])
        module.write_beads(path, names, chains, positions[[0, 1, 1]])
        assert not any(line.startswith('CRYST1') for line in open(path))
    # a straight chain 18 nm long along z, and a short one; the cutoff of COCOMO2, 3 nm
    rod = np.array([[0, 0, 0.5*k] for k in range(37)])
    two = np.vstack([rod, [[5, 5, 5], [5, 5, 5.5]]])
    labels = ['A']*37 + ['B']*2
    warn = cocomo2.periodic_image_warnings
    assert warn(two, labels, 40, 3.0) == []
    assert warn(two, labels, (20, 20, 20), 3.0) == [
        'chain A extends 18.0 nm along z: with the cutoff of 3 nm it may interact with its own periodic image '
        '(box 20 nm)']
    assert warn(two, labels, (20, 20, 30), 3.0) == [
        'chain A is up to 18.0 nm across: with the cutoff of 3 nm it may interact with its own periodic image if it '
        'rotates (box 20 x 20 x 30 nm)']
    assert len(warn(two, labels, (5, 5, 30), 3.0)) == 1       # chain B, 0.5 nm long, still fits


BOX_SCRIPTS = [
    # script, options, spacing (nm), a rectangular box with whole numbers of spacings
    ('opep/main.py', ['--preset', 'smoke'], 0.5, ['10', '11', '12']),
    ('cocomo/diffusion.py', ['--preset', 'smoke'], 0.5, ['10', '11', '12']),
    ('cocomo/kick.py', ['--preset', 'peptide'], 0.3, ['9', '9.6', '10.2']),
]


def _built_box(monkeypatch, tmp_path, script, arguments):
    """The grid of LBMForce (None without it) and the box vectors of the System and of the Topology (None for
    kick.py, which has no Topology) when the script runs with arguments; it stops at the Context."""
    import runpy
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit
    from openmmlbm import LBMForce

    class Built(Exception):
        pass

    built = {'grid': None, 'topology': None}
    setGridSize = LBMForce.setGridSize
    def grid(force, *nodes):
        built['grid'] = list(nodes)
        return setGridSize(force, *nodes)
    def vectors(box):
        return [[round(value, 12) for value in v.value_in_unit(unit.nanometer)] for v in box]
    def simulation(self, topology, system, *rest, **options):
        built['topology'] = vectors(topology.getPeriodicBoxVectors())
        built['system'] = vectors(system.getDefaultPeriodicBoxVectors())
        raise Built
    def context(self, system, *rest, **options):
        built['system'] = vectors(system.getDefaultPeriodicBoxVectors())
        raise Built
    monkeypatch.setattr(LBMForce, 'setGridSize', grid)
    monkeypatch.setattr(app.Simulation, '__init__', simulation)
    monkeypatch.setattr(mm.Context, '__init__', context)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', [script, '--platform', 'Reference'] + arguments)
    sys.path.insert(0, os.path.dirname(os.path.join(EXAMPLES, script)))
    with pytest.raises(Built):
        runpy.run_path(os.path.join(EXAMPLES, script), run_name='__main__')
    return built


@pytest.mark.parametrize('script,options,spacing,box', BOX_SCRIPTS, ids=[run[0] for run in BOX_SCRIPTS])
def test_rectangular_box_system(tmp_path, monkeypatch, script, options, spacing, box):
    """--box LX LY LZ: the grid of LBMForce has the nodes of each side, and the System and the Topology have the
    three box vectors; with --no-lb the sides need not be whole numbers of spacings, and there is no grid; --box L
    builds the same as --box L L L."""
    sides = [float(side) for side in box]
    expected = [[sides[0], 0, 0], [0, sides[1], 0], [0, 0, sides[2]]]
    built = _built_box(monkeypatch, tmp_path, script, options + ['--box'] + box)
    assert built['grid'] == [round(side/spacing) for side in sides]
    assert built['system'] == expected
    assert built['topology'] in (None, expected) and (built['topology'] is None) == (script == 'cocomo/kick.py')
    odd = ['10.1', '10.2', '10.3']
    built = _built_box(monkeypatch, tmp_path, script, options + ['--box'] + odd + ['--no-lb'])
    assert built['grid'] is None
    assert built['system'] == [[10.1, 0, 0], [0, 10.2, 0], [0, 0, 10.3]]
    cubic = _built_box(monkeypatch, tmp_path, script, options + ['--box', box[0]])
    assert cubic == _built_box(monkeypatch, tmp_path, script, options + ['--box'] + 3*[box[0]])
    assert cubic['grid'] == 3*[round(sides[0]/spacing)]


@pytest.mark.parametrize('script,options,spacing,box', BOX_SCRIPTS, ids=[run[0] for run in BOX_SCRIPTS])
def test_rectangular_box_errors(tmp_path, script, options, spacing, box):
    """--box takes one or three finite and positive sides; with the fluid each must be a whole number of lattice
    spacings, and the error names the side; kick.py takes --box or --nodes, not both, and --nodes one or three
    positive numbers."""
    command = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference'] + options
    cases = [(['--box', '10', '10'], 'the box takes one side (a cubic box) or three sides (x y z), not 2 values'),
             (['--box', '10', '10', '10', '10'], 'not 4 values'),
             (['--box', '0'], 'the sides of the box must be finite and positive, not 0 0 0 nm'),
             (['--box', '10', '-10', '10'], 'finite and positive, not 10 -10 10 nm'),
             (['--box', 'nan', '10', '10'], 'finite and positive'),
             (['--box', box[0], box[1], str(float(box[2]) + 0.1)],
              'the side of the box along z, %g nm, is not a whole number of lattice spacings of %g nm' % (
                  float(box[2]) + 0.1, spacing))]
    if script == 'cocomo/kick.py':
        cases += [(['--box', '9', '--nodes', '30'], 'give either --box or --nodes'),
                  (['--nodes', '24', '24'], '--nodes takes one positive number of nodes (a cubic box) or three'),
                  (['--nodes', '24', '0', '24'], '--nodes takes one positive number')]
    for arguments, message in cases:
        result = subprocess.run(command + arguments + ['--steps', '1'], cwd=tmp_path, capture_output=True, text=True,
                                timeout=600)
        assert result.returncode == 2 and message in result.stderr, (arguments, result.stderr[-500:])


def test_kick_nodes_and_box(tmp_path, monkeypatch):
    """kick.py: --nodes NX NY NZ gives the box of the nodes times the spacing; --box with the fluid gives the nodes
    of each side and the box of the nodes times the spacing, as before."""
    built = _built_box(monkeypatch, tmp_path, 'cocomo/kick.py', ['--preset', 'peptide', '--nodes', '20', '22', '24'])
    assert built['grid'] == [20, 22, 24]
    assert built['system'] == [[6.0, 0, 0], [0, 6.6, 0], [0, 0, 7.2]]
    built = _built_box(monkeypatch, tmp_path, 'cocomo/kick.py', ['--preset', 'peptide', '--nodes', '24'])
    assert built['grid'] == [24]*3 and built['system'] == [[7.2, 0, 0], [0, 7.2, 0], [0, 0, 7.2]]


EQUIVALENT_RUNS = [
    # script, options, the files that the run writes and that must be equal
    ('opep/main.py', ['--preset', 'smoke', '--steps', '20', '--report', '10'],
     ['_com.txt', '_temperature.txt', '_final.xml', '_inputs.json']),
    ('opep/main.py', ['--preset', 'smoke', '--steps', '20', '--report', '10', '--no-lb'],
     ['_com.txt', '_temperature.txt', '_final.xml', '_inputs.json']),
    ('cocomo/diffusion.py', ['--preset', 'smoke', '--steps', '20', '--report', '10'],
     ['_com.txt', '_temperature.txt', '_final.xml', '_inputs.json']),
    ('cocomo/kick.py', ['--preset', 'peptide', '--steps', '5'], ['.txt']),
]


@pytest.mark.parametrize('script,options,files', EQUIVALENT_RUNS, ids=['%s %s' % (s, ' '.join(o[2:])) for s, o, f
                                                                         in EQUIVALENT_RUNS])
def test_cubic_box_equivalent(tmp_path, script, options, files):
    """--box L and --box L L L give the same files and the same printed summary, with the cubic box printed as
    before ('box 10 nm', '20^3 nodes')."""
    import re
    side = '9' if script == 'cocomo/kick.py' else '10'
    outputs = []
    for box in ([side], [side]*3):
        output = 'run%d' % len(box)
        name = output + '.txt' if script == 'cocomo/kick.py' else output
        command = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference'] + options + \
            ['--box'] + box + ['--output', name]
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stderr[-2000:]
        printed = [line for line in result.stdout.splitlines()       # without the reports and their speed
                   if 'Speed' not in line and not re.fullmatch(r'[-+0-9.,eE"\s]*', line)]
        outputs.append(printed)
    assert outputs[0] == [line.replace('run3', 'run1') for line in outputs[1]]
    summary = '\n'.join(outputs[0])
    assert ('box %s nm' % ('9.0' if script == 'cocomo/kick.py' else side)) in summary
    if '--no-lb' not in options:
        assert ('%d^3' % (30 if script == 'cocomo/kick.py' else 20)) in summary
    for suffix in files:
        first, second = (tmp_path/('run1' + suffix)).read_text(), (tmp_path/('run3' + suffix)).read_text()
        assert first == second, suffix


@pytest.mark.parametrize('script', ['opep/main.py', 'cocomo/diffusion.py'])
def test_rectangular_box_restart(tmp_path, script):
    """A run in a rectangular box split in two with --checkpoint and --restart gives the same output as an
    uninterrupted run; a restart with another box stops, because its System differs."""
    common = [sys.executable, os.path.join(EXAMPLES, script), '--platform', 'Reference', '--preset', 'smoke',
              '--report', '10', '--checkpoint', '20']
    def run(arguments, box=('10', '11', '12')):
        return subprocess.run(common + ['--box'] + list(box) + arguments, cwd=tmp_path, capture_output=True,
                              text=True, timeout=600)
    result = run(['--steps', '60', '--output', 'whole'])
    assert result.returncode == 0 and 'box 10 x 11 x 12 nm' in result.stdout, result.stderr[-2000:]
    assert '20 x 22 x 24' in result.stdout
    assert run(['--steps', '30', '--output', 'split']).returncode == 0
    result = run(['--steps', '60', '--output', 'split', '--restart'])
    assert result.returncode == 0 and 'Restarted from split.chk at step 20' in result.stdout, result.stderr[-2000:]
    for suffix in ('_com.txt', '_temperature.txt'):
        assert (tmp_path/('whole' + suffix)).read_text() == (tmp_path/('split' + suffix)).read_text()
    result = run(['--steps', '60', '--output', 'split', '--restart'], box=('10', '12', '11'))
    assert result.returncode != 0 and 'the System of the restart differs from that of the run' in result.stderr, \
        result.stderr[-2000:]


def test_periodic_image_warning(tmp_path):
    """The drivers warn, without stopping, when a chain of the starting structure may meet its own periodic image:
    ubiquitin of OPEP8 in a box 4 nm thick along z, with the cutoff of 1 nm; not in the box of the preset."""
    command = [sys.executable, os.path.join(EXAMPLES, 'opep', 'main.py'), '--platform', 'Reference', '--preset',
               'smoke', '--no-lb', '--steps', '0', '--report', '10']
    result = subprocess.run(command + ['--box', '10', '10', '4'], cwd=tmp_path, capture_output=True, text=True,
                            timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    assert 'Warning: chain A extends' in result.stderr and 'along z: with the cutoff of 1 nm it may interact with ' \
        'its own periodic image (box 10 x 10 x 4 nm)' in result.stderr
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0 and 'Warning: chain' not in result.stderr, result.stderr[-2000:]


# Finite-size correction of the diffusion in a rectangular periodic box: cocomo/finite_size.py and msd.py.

def _finite_size():
    sys.path.insert(0, os.path.join(EXAMPLES, 'cocomo'))
    import finite_size
    return finite_size


def _integer_vectors(limits):
    """The integer vectors m != 0 with |m_a| <= limits[a]."""
    import numpy as np
    ranges = [np.arange(-int(limit), int(limit) + 1) for limit in limits]
    m = np.stack(np.meshgrid(*ranges, indexing='ij'), axis=-1).reshape(-1, 3).astype(float)
    return m[np.any(m != 0, axis=1)]


def _kikugawa_zeta(sides, alpha):
    """zeta_a = C_a L_a from the other Ewald splitting, with the background term -pi/(alpha^2 V) (Kikugawa et al.
    2015; Busch and Paschek 2023, eq 4), summed over boxes of images 13/alpha wide and of reciprocal vectors 26 alpha
    wide: an independent check of finite_size.py."""
    import math
    import numpy as np
    sides = np.asarray(sides, dtype=float)
    volume = np.prod(sides)
    n = _integer_vectors(np.ceil(6.5/(alpha*sides)))*sides
    r = np.sqrt((n**2).sum(axis=1))
    erfc = np.array([math.erfc(alpha*x) for x in r])
    gauss = 2*alpha/math.sqrt(math.pi)*np.exp(-(alpha*r)**2)
    real = (0.5*(erfc/r)[:, None] + 0.5*(n/r[:, None])**2*(erfc/r + gauss)[:, None]).sum(axis=0)
    k = 2*math.pi*_integer_vectors(np.ceil(13*alpha*sides/(2*math.pi)))/sides
    k2 = (k**2).sum(axis=1)
    damp = np.exp(-k2/(4*alpha**2))
    fourier = ((4*damp/k2)[:, None] - (k**2/(alpha**2*k2[:, None]))*(damp*(1 + 4*alpha**2/k2))[:, None]).sum(axis=0)
    bracket = real + math.pi/volume*fourier - math.pi/(alpha**2*volume) - alpha/math.sqrt(math.pi)
    return -1.5*sides*bracket


def _wigner_mean(sides, alpha):
    """The mean of C_a over the three axes from the isotropic Ewald sum of Yeh and Hummer 2004 (eq 11), which holds
    for any lattice: minus the bracket of that equation."""
    import math
    import numpy as np
    sides = np.asarray(sides, dtype=float)
    volume = np.prod(sides)
    r = np.sqrt(((_integer_vectors(np.ceil(6.5/(alpha*sides)))*sides)**2).sum(axis=1))
    k2 = ((2*math.pi*_integer_vectors(np.ceil(13*alpha*sides/(2*math.pi)))/sides)**2).sum(axis=1)
    bracket = (-2*alpha/math.sqrt(math.pi) + sum(math.erfc(alpha*x)/x for x in r)
               + (4*math.pi*np.exp(-k2/(4*alpha**2))/(k2*volume)).sum() - math.pi/(volume*alpha**2))
    return -bracket


# Table I of Busch and Paschek 2024 (PCCP 26, 2907; arXiv 2310.01026): boxes with L_y/L_z = L_x/L_y = q, zeta_a =
# C_a L_a; their last row is the box where zeta_x vanishes.
BUSCH_PASCHEK_2024 = [
    (0.95, (2.5828924663, 2.828555577, 3.096529075)), (0.90, (2.3170121640, 2.800065379, 3.378128871)),
    (0.85, (2.0355569516, 2.747235325, 3.688644375)), (0.80, (1.7339175977, 2.663352789, 4.036025562)),
    (0.75, (1.4069966828, 2.538694622, 4.429678724)), (0.70, (1.0490574329, 2.359206961, 4.880643368)),
    (0.65, (0.6533320232, 2.104440785, 5.402004186)), (0.60, (0.2113689766, 1.744178359, 6.009538053)),
    (0.57804765578, (0.0, 1.541707906, 6.308282188)),
]


def test_finite_size_coefficients():
    """finite_size.py: the cubic constant 2.837297; independent of the Ewald parameter and converged in the cutoff of
    the sums; the components permute with the sides, are equal for equal sides and scale as 1/L; the boxes of Busch
    and Paschek (2023: L_z/L_x = L_z/L_y = 2.7933596497, zeta_x = zeta_y = 0, zeta_z = 8.1711245653; 2024: their
    table I), with an absolute tolerance on zeta, since some components vanish; the other Ewald splitting, with the
    background term, and the isotropic sum of Yeh and Hummer for the mean, also where components are negative."""
    import itertools
    import math
    import numpy as np
    fs = _finite_size()
    for side in (1.0, 7.0, 20.0):
        assert np.allclose(fs.coefficients(side)*side, fs.CUBIC, rtol=0, atol=1e-11)
    assert abs(fs.CUBIC - 2.8372974795) < 1e-10 and abs(fs.CUBIC - 2.837297) < 1e-6
    shapes = [(1, 1, 1), (1, 1, 2.7933596497), (1, 2, 7), (3, 1, 1), (1, 1, 10), (5, 5, 1), (0.3, 1, 2)]
    for shape in shapes:
        reference = fs.reduced_coefficients(shape)
        for alpha in (0.5, 1.0, 3.0, 5.0):
            assert np.allclose(fs.reduced_coefficients(shape, alpha=alpha), reference, rtol=0, atol=1e-11), shape
        assert np.allclose(fs.reduced_coefficients(shape, cut=8.0), reference, rtol=0, atol=1e-13), shape
        for order in itertools.permutations(range(3)):
            assert np.allclose(fs.reduced_coefficients(np.array(shape)[list(order)]), reference[list(order)],
                               rtol=0, atol=1e-12)
        for scale in (0.1, 3.0, 50.0):
            assert np.allclose(fs.coefficients(np.array(shape)*scale)*scale, fs.coefficients(shape), rtol=1e-12)
    c = fs.coefficients((4, 4, 9))
    assert abs(c[0] - c[1]) < 1e-14
    sides = np.array([1, 1, 2.7933596497])
    zeta = fs.coefficients(sides)*sides
    assert abs(zeta[0]) < 1e-9 and abs(zeta[1]) < 1e-9 and abs(zeta[2] - 8.1711245653) < 1e-9
    for q, expected in BUSCH_PASCHEK_2024:
        sides = np.array([q*q, q, 1.0])
        assert np.allclose(fs.coefficients(sides)*sides, expected, rtol=0, atol=1e-9), q
    for shape in [(1, 1, 1), (1, 1, 2), (1, 1, 4), (1, 2, 7), (2.5, 2.5, 1), (0.3, 1, 2)]:
        zeta = fs.coefficients(shape)*np.array(shape)
        assert np.allclose(zeta, _kikugawa_zeta(shape, 2/min(shape)), rtol=0, atol=1e-9), shape
        assert abs(fs.coefficients(shape).mean() - _wigner_mean(shape, 2/min(shape))) < 1e-9, shape
    zeta = fs.coefficients((1, 1, 4))*np.array([1, 1, 4])
    assert zeta[0] < -1.8 and zeta[2] > 11                                  # faster along the short sides
    assert fs.coefficients((2.5255699178861, 2.5255699178861, 1))[2] == pytest.approx(0, abs=1e-9)   # film


def test_finite_size_units():
    """finite_size.py: the correction k_B T C/(6 pi eta) in nm^2/ps against the formula of Yeh and Hummer in SI
    units, for water at 310 K (eta = rho nu = 993.3 kg/m^3 x 0.696e-6 m^2/s) in a cubic box of 10 nm; 1 mPa s in
    Da/(nm ps); errors for a box with two sides, and for a temperature, a viscosity, a density, an Ewald parameter or
    an edge of the sums that is not finite and positive, the kinematic viscosity and the density checked each before
    their product."""
    import math
    import numpy as np
    fs = _finite_size()
    eta = fs.dynamic_viscosity(0.696, 993.3)
    assert eta == pytest.approx(0.696*993.3*1e-6/1.66053906660e-27*1e-21, rel=1e-9)
    assert fs.MPA_S == pytest.approx(1e-3/1.66053906660e-27*1e-21, rel=1e-9)
    si = 1.380649e-23*310*2.8372974795/(6*math.pi*993.3*0.696e-6*10e-9)      # m^2/s
    assert np.allclose(fs.correction(10, 310, eta), si*1e6, rtol=1e-8)     # 1 m^2/s = 1e6 nm^2/ps
    with pytest.raises(ValueError):
        fs.coefficients((10, 10))
    with pytest.raises(ValueError):
        fs.correction(10, 310, 0)
    for bad in (math.inf, -math.inf, math.nan, 0.0, -1.0):
        with pytest.raises(ValueError, match='temperature'):
            fs.correction(10, bad, eta)
        with pytest.raises(ValueError, match='the viscosity'):
            fs.correction(10, 310, bad)
        with pytest.raises(ValueError, match='kinematic viscosity'):
            fs.dynamic_viscosity(bad, 993.3)
        with pytest.raises(ValueError, match='density'):
            fs.dynamic_viscosity(0.696, bad)
        with pytest.raises(ValueError, match='alpha'):
            fs.reduced_coefficients(10, alpha=bad)
        with pytest.raises(ValueError, match='cut'):
            fs.coefficients(10, cut=bad)
        with pytest.raises(ValueError, match='box'):
            fs.coefficients((10, bad, 10))
    with pytest.raises(ValueError, match='kinematic viscosity'):
        fs.dynamic_viscosity(-0.696, -993.3)                  # a positive product of two negative values


def test_msd_finite_size(tmp_path):
    """msd.py --finite-size: the measured D, D_x, D_y and D_z are printed as before, then the coefficients, the
    correction of each component and the corrected values, whose mean is the corrected D; the viscosity is either
    dynamic (mPa s) or kinematic with the density; without --finite-size the output is that of before."""
    import numpy as np
    fs = _finite_size()
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, np.sqrt(2*0.002*100.0), (2000, 3)), axis=0)
    np.savetxt(tmp_path/'com.txt', np.column_stack([100.0*np.arange(len(x)), x]))
    script = [sys.executable, os.path.join(EXAMPLES, 'cocomo', 'msd.py'), 'com.txt']
    def run(arguments):
        return subprocess.run(script + arguments, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    plain = run([])
    assert plain.returncode == 0 and 'Finite-size' not in plain.stdout
    box, eta = [10, 10, 25], fs.dynamic_viscosity(0.696, 993.3)
    expected = fs.correction(box, 310, eta)*1e3                                       # nm^2/ns
    for viscosity in (['--viscosity', '0.696', '--density', '993.3'], ['--dynamic-viscosity', '%.12g' % (eta/fs.MPA_S)]):
        result = run(['--finite-size', '--box', '10', '10', '25', '--temperature', '310'] + viscosity)
        assert result.returncode == 0, result.stderr
        assert result.stdout.startswith(plain.stdout.rsplit('MSD written', 1)[0])        # the measured values first
        lines = {line.split(' = ')[0]: line.split(' = ')[1] for line in result.stdout.splitlines() if ' = ' in line}
        measured = np.array([float(v.rstrip(',')) for v in lines['D_x, D_y, D_z'].split()[:3]])
        correction = np.array([float(v.rstrip(',')) for v in lines['Correction of D_x, D_y, D_z'].split()[:3]])
        corrected = np.array([float(v.rstrip(',')) for v in lines['Corrected D_x, D_y, D_z'].split()[:3]])
        assert np.allclose(correction, expected, rtol=1e-3)
        assert np.allclose(corrected, measured + correction, rtol=1e-3)
        assert float(lines['Corrected D'].split()[0]) == pytest.approx(corrected.mean(), rel=1e-3)
    for arguments, message in ((['--finite-size', '--temperature', '310', '--dynamic-viscosity', '0.7'], '--box'),
                               (['--finite-size', '--box', '10', '--dynamic-viscosity', '0.7'], '--temperature'),
                               (['--finite-size', '--box', '10', '--temperature', '310'], 'viscosity'),
                               (['--finite-size', '--box', '10', '--temperature', '310', '--viscosity', '0.7'],
                                '--density'),
                               (['--finite-size', '--box', '10', '10', '--temperature', '310', '--dynamic-viscosity',
                                 '0.7'], 'one side or three'),
                               (['--finite-size', '--box', '10', '-10', '10', '--temperature', '310',
                                 '--dynamic-viscosity', '0.7'], 'finite and positive'),
                               (['--finite-size', '--box', '10', '--temperature', 'inf', '--dynamic-viscosity', '0.7'],
                                'the temperature must be finite and positive'),
                               (['--finite-size', '--box', '10', '--temperature', 'nan', '--dynamic-viscosity', '0.7'],
                                'the temperature must be finite and positive'),
                               (['--finite-size', '--box', '10', '--temperature', '310', '--dynamic-viscosity', 'nan'],
                                'the dynamic viscosity must be finite and positive'),
                               (['--finite-size', '--box', '10', '--temperature', '310', '--dynamic-viscosity', '-0.7'],
                                'the dynamic viscosity must be finite and positive'),
                               (['--finite-size', '--box', '10', '--temperature', '310', '--viscosity', '-0.696',
                                 '--density', '-993.3'], 'the kinematic viscosity must be finite and positive'),
                               (['--finite-size', '--box', '10', '--temperature', '310', '--viscosity', '0.696',
                                 '--density', 'inf'], 'the density must be finite and positive')):
        result = run(arguments)
        assert result.returncode == 2 and message in result.stderr, (arguments, result.stderr)
