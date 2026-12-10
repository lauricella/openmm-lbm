# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""Check that a run of python/tests/mpi_decomposition.py has passed.

A run that stops early, hangs until a timeout or loses a rank prints no FAILED line, so the absence of FAILED is not
enough. A run passes only if all of these hold:
- mpirun (or the timeout around it) exited with code 0;
- no line of the log has FAILED;
- every rank, 0 to px*py*pz - 1, printed every line that the script prints with these arguments, once, and no line of
  another run (another number of ranks or another decomposition) is in the log.

Usage, with the arguments given to mpi_decomposition.py:

    timeout 3600 mpirun -n 4 python python/tests/mpi_decomposition.py 2 2 1 --grid 8 10 12 > out.txt 2>&1; rc=$?
    python devtools/check_mpi_decomposition.py out.txt $rc 2 2 1 --grid 8 10 12

It prints one line per rank with the lines seen and expected, the missing and the unexpected ones, then PASSED or NOT
PASSED, and exits with 0 or 1. Only the Python standard library is needed: the log can be checked anywhere.

The expected lines follow the control flow of mpi_decomposition.py and must change with it (the CI checks both):
- every rank: the 8 fluid cases, checkpoint, the 15 particle cases (particles_...), thermal, thermal_Keys, copies,
  unchecked, andersen and single_chk; determinism on CUDA and HIP; platforms with the optional second platform;
- rank 0 also: fluctuating, borders_... of the 15 particle cases, single_file, vtk_single, vtk_double; independence
  when px is 2 or 4 and divides the nodes along x; checkpoint_centered, checkpoint_faces and checkpoint_thermal, each
  once for the same decomposition, once for another one (the ranks along x, y or z, the first that the lattice allows)
  and once for one domain.
mpirun may join the lines of two ranks into one, so the records are searched in the whole line.
"""

import collections
import re
import sys

FLUID = ['periodic', 'bounceback', 'regularized', 'faces', 'dvfaces', 'removal', 'velocityhalo', 'densityhalo']
PARTICLES = ['explicit', 'centered', 'faces'] + ['%s_%s' % (drag, stencil)
                                                 for drag in ('explicit', 'centered', 'openfaces', 'faces')
                                                 for stencil in ('Trilinear', 'ThreePoint', 'Keys')]
DEFAULT_GRID = (8, 6, 6)
RECORD = re.compile(r'rank (\d+)/(\d+) \((\d+), (\d+), (\d+)\) (\S+)')
TIMEOUT_CODES = {124: 'timeout', 137: 'killed (SIGKILL, also after a timeout)', 143: 'terminated (SIGTERM)'}


def parse(arguments):
    """The decomposition, the lattice, the platform and the second platform, as mpi_decomposition.py reads them."""
    args = list(arguments)
    options = {}
    for name in ('--platform', '--precision', '--devices'):
        if name in args:
            i = args.index(name)
            options[name] = args[i + 1]
            del args[i:i + 2]
    grid = DEFAULT_GRID
    if '--grid' in args:
        i = args.index('--grid')
        grid = tuple(int(a) for a in args[i + 1:i + 4])
        del args[i:i + 4]
    decomposition = tuple(int(a) for a in args[0:3])
    if len(decomposition) != 3 or len(grid) != 3:
        raise ValueError('the arguments must start with px py pz, and --grid takes three numbers')
    other_platform = args[3] if len(args) > 3 else None
    return decomposition, grid, options.get('--platform', 'Reference'), other_platform


def expected(decomposition, grid, platform, other_platform):
    """The lines that rank 0 and every other rank print, as counters of their labels."""
    px, py, pz = decomposition
    size = px*py*pz
    every = FLUID + ['checkpoint'] + ['particles_' + case for case in PARTICLES] + \
        ['thermal', 'thermal_Keys', 'copies', 'unchecked', 'andersen', 'single_chk']
    if platform in ('CUDA', 'HIP'):
        every.append('determinism')
    if other_platform is not None:
        every.append('platforms')
    root = every + ['fluctuating'] + ['borders_' + case for case in PARTICLES] + ['single_file', 'vtk_single',
                                                                                  'vtk_double']
    if px in (2, 4) and grid[0] % px == 0:
        root.append('independence')
    others = [d for d in ((size, 1, 1), (1, size, 1), (1, 1, size)) if d != decomposition and
              all(p <= n for p, n in zip(d, grid))][:1] + [(1, 1, 1)]
    for case in ('centered', 'faces', 'thermal'):
        root += ['checkpoint_' + case]*(1 + len(others))
    return collections.Counter(root), collections.Counter(every)


def check(lines, exit_code, arguments):
    """The report lines and whether the run passed."""
    decomposition, grid, platform, other_platform = parse(arguments)
    size = decomposition[0]*decomposition[1]*decomposition[2]
    root, every = expected(decomposition, grid, platform, other_platform)
    seen = collections.defaultdict(collections.Counter)
    foreign = merged = failed = 0
    for line in lines:
        failed += 'FAILED' in line
        records = list(RECORD.finditer(line))
        merged += len(records) > 1
        for m in records:
            r, n = int(m.group(1)), int(m.group(2))
            if n != size or r >= n or tuple(int(m.group(k)) for k in (3, 4, 5)) != decomposition:
                foreign += 1
            else:
                seen[r][m.group(6)] += 1
    report, problems = [], []
    if exit_code != 0:
        problems.append('exit code %d%s' % (exit_code, ' (%s)' % TIMEOUT_CODES[exit_code]
                                            if exit_code in TIMEOUT_CODES else ''))
    if failed:
        problems.append('%d lines with FAILED' % failed)
    if not any(line.strip() for line in lines):
        problems.append('empty log')
    if foreign:
        problems.append('%d lines of another run (other number of ranks or decomposition)' % foreign)
    for r in range(size):
        want = root if r == 0 else every
        missing, extra = want - seen[r], seen[r] - want
        report.append('rank %d: %d of %d lines%s%s' % (
            r, sum((seen[r] & want).values()), sum(want.values()),
            '; missing %s' % ', '.join('%s x%d' % kv if kv[1] > 1 else kv[0] for kv in sorted(missing.items()))
            if missing else '',
            '; unexpected %s' % ', '.join('%s x%d' % kv for kv in sorted(extra.items())) if extra else ''))
        if missing or extra:
            problems.append('rank %d incomplete or with unexpected lines' % r)
    ok = not problems
    report.append('%s: %s %s, exit code %d, %d FAILED, %d ranks, %d joined lines%s' % (
        'PASSED' if ok else 'NOT PASSED', 'x'.join(str(p) for p in decomposition), platform, exit_code, failed, size,
        merged, '' if ok else ' -- ' + '; '.join(problems)))
    return report, ok


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    try:
        exit_code = int(argv[1])
    except ValueError:
        print('NOT PASSED: no exit code (%r); the run must record the exit code of mpirun' % argv[1])
        return 1
    with open(argv[0], errors='replace') as f:
        lines = f.read().splitlines()
    report, ok = check(lines, exit_code, argv[2:])
    print('\n'.join(report))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
