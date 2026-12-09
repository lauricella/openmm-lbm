# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""Mean square displacement and diffusion coefficient of the centre of mass.

Reads the file <prefix>_com.txt written by diffusion.py (time in ps, centre of mass x y z in nm, not
wrapped into the box), computes the mean square displacement MSD(t) averaged over all time origins,
for lag times up to a tenth of the run, and fits MSD = 6 D t + c over a range of lag times.  The
components are fitted as MSD_x = 2 D_x t + c.

    python msd.py sod1_lb_on_com.txt

The MSD is written to <input>.msd (lag time in ps, MSD total, x, y, z in nm^2).  For a free particle
of mass M with friction gamma and no hydrodynamics, D = kT/(M gamma).

--finite-size adds the hydrodynamic finite-size correction of the periodic box to each component, after printing
the measured values, which it does not replace (finite_size.py; docs/user_guide/finite_size.md):

    D_a,inf = D_a,PBC + k_B T C_a/(6 pi eta),   a = x, y, z,

with the coefficients C_a of the box (--box L for a cubic box, --box LX LY LZ for a rectangular one, nm), the
temperature (--temperature, K) and the dynamic viscosity eta, given either directly (--dynamic-viscosity, mPa s) or
as the kinematic viscosity and the density of the scripts (--viscosity, nm^2/ps, and --density, kg/m^3: eta = rho
nu).  The corrected D is the mean of the three corrected components.  The correction is the leading hydrodynamic term
of a large box; it does not correct direct interactions with the periodic images, conformational changes or a
lattice too coarse for the molecule.

    python msd.py sod1_lb_on_com.txt --finite-size --box 15 15 30 --temperature 310 --viscosity 0.696 --density 993.3
"""

import argparse

import numpy as np

import finite_size


def msd(positions, maxLag):
    """MSD of the positions (frames x 3) for lags 0..maxLag frames, averaged over all time origins;
    returns an array (maxLag + 1) x 3 with the three components."""
    result = np.zeros((maxLag + 1, 3))
    for lag in range(1, maxLag + 1):
        d = positions[lag:] - positions[:-lag]
        result[lag] = (d**2).mean(axis=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('com', help='file with time (ps) and centre of mass x y z (nm)')
    parser.add_argument('--max-lag', type=float, default=0.1,
                        help='largest lag time, as a fraction of the run (default 0.1)')
    parser.add_argument('--fit', type=float, nargs=2, default=[0.1, 0.9], metavar=('FROM', 'TO'),
                        help='range of the fit, as fractions of the largest lag time (default 0.1 0.9)')
    correction = parser.add_argument_group('finite-size correction (--finite-size)')
    correction.add_argument('--finite-size', action='store_true',
                            help='also print the diffusion coefficients corrected for the size of the periodic box')
    correction.add_argument('--box', type=float, nargs='+', metavar='L',
                            help='side of the cubic box, or the three sides LX LY LZ (nm)')
    correction.add_argument('--temperature', type=float, help='temperature of the run (K)')
    correction.add_argument('--dynamic-viscosity', type=float, metavar='ETA',
                            help='dynamic viscosity of the fluid (mPa s), instead of --viscosity and --density')
    correction.add_argument('--viscosity', type=float, help='kinematic viscosity of the fluid (nm^2/ps)')
    correction.add_argument('--density', type=float, help='density of the fluid (kg/m^3), with --viscosity')
    args = parser.parse_args()
    if args.finite_size:
        if args.box is None or args.temperature is None:
            parser.error('--finite-size needs the box (--box) and the temperature (--temperature)')
        if (args.dynamic_viscosity is None) == (args.viscosity is None):
            parser.error('--finite-size needs the viscosity: either --dynamic-viscosity or --viscosity with --density')
        if args.viscosity is not None and args.density is None:
            parser.error('--viscosity needs the density of the fluid, --density (kg/m^3)')
        if len(args.box) not in (1, 3):
            parser.error('--box takes one side or three sides (x y z), not %d values' % len(args.box))
        if args.dynamic_viscosity is not None and not (np.isfinite(args.dynamic_viscosity) and
                                                       args.dynamic_viscosity > 0):
            parser.error('the dynamic viscosity must be finite and positive, not %g mPa s' % args.dynamic_viscosity)
        try:                    # the box, the temperature and the viscosity, before reading the trajectory
            eta = (args.dynamic_viscosity*finite_size.MPA_S if args.dynamic_viscosity is not None else
                   finite_size.dynamic_viscosity(args.viscosity, args.density))
            finite_size.correction(args.box, args.temperature, eta)
        except ValueError as error:
            parser.error(str(error))
    elif any(value is not None for value in (args.box, args.temperature, args.dynamic_viscosity, args.viscosity,
                                              args.density)):
        parser.error('--box, --temperature and the viscosity are used only with --finite-size')

    data = np.loadtxt(args.com, ndmin=2)
    t, x = data[:, 0], data[:, 1:4]
    dt = t[1] - t[0]
    if not np.allclose(np.diff(t), dt):
        raise ValueError('the times must be equally spaced')
    maxLag = int(args.max_lag*(len(t) - 1))
    if maxLag < 2:
        raise ValueError('the run is too short: %d frames' % len(t))
    components = msd(x, maxLag)
    lags = dt*np.arange(maxLag + 1)
    total = components.sum(axis=1)
    np.savetxt(args.com + '.msd', np.column_stack([lags, total, components]),
               header='lag time (ps), MSD total, x, y, z (nm^2)', fmt='%.6g')

    first, last = int(args.fit[0]*maxLag), int(args.fit[1]*maxLag)
    fitted = slice(max(first, 1), last + 1)
    slope = np.polyfit(lags[fitted], total[fitted], 1)[0]
    slopes = [np.polyfit(lags[fitted], components[fitted, k], 1)[0] for k in range(3)]
    print('%d frames every %g ps; lags up to %g ps; fit from %g to %g ps' % (
        len(t), dt, lags[-1], lags[fitted][0], lags[fitted][-1]))
    # 1 nm^2/ps = 1e3 nm^2/ns = 1e5 A^2/ns
    print('D = %.4g nm^2/ns = %.4g A^2/ns' % (slope/6*1e3, slope/6*1e5))
    print('D_x, D_y, D_z = %.4g, %.4g, %.4g nm^2/ns' % tuple(s/2*1e3 for s in slopes))
    if args.finite_size:
        sides = np.array(args.box if len(args.box) == 3 else 3*args.box)
        coefficients = finite_size.coefficients(sides)
        added = finite_size.correction(sides, args.temperature, eta)*1e3                  # nm^2/ns
        corrected = np.array(slopes)/2*1e3 + added
        print('Finite-size correction: box %s nm, %g K, dynamic viscosity %.4g mPa s' % (
            ' x '.join('%g' % side for side in sides), args.temperature, eta/finite_size.MPA_S))
        print('C_x, C_y, C_z = %.6g, %.6g, %.6g 1/nm (zeta = C L: %.6g, %.6g, %.6g)' % (
            *coefficients, *(coefficients*sides)))
        print('Correction of D_x, D_y, D_z = %.4g, %.4g, %.4g nm^2/ns' % tuple(added))
        print('Corrected D_x, D_y, D_z = %.4g, %.4g, %.4g nm^2/ns' % tuple(corrected))
        print('Corrected D = %.4g nm^2/ns = %.4g A^2/ns (mean of the three components)' % (
            corrected.mean(), corrected.mean()*1e2))
    print('MSD written to', args.com + '.msd')


if __name__ == '__main__':
    main()
