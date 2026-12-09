# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""Finite-size correction of the translational diffusion in a rectangular periodic box.

A particle that diffuses in a periodic box feels, through the fluid, its own periodic images.  In the limit of a
large box (the box much larger than the particle and than the lattice spacing) the mobility tensor of the particle
is that of an infinite fluid plus

    dG = lim_{r -> 0} [G_PBC(r) - G_inf(r)],

where G_inf(r) = (1 + r r/r^2)/(8 pi eta r) is the Oseen tensor and G_PBC the periodic one with zero mean flow,

    G_PBC(r) = (1/(eta V)) sum_{k != 0} (1 - k k/k^2) exp(i k.r)/k^2,

the k = 0 term excluded (Hasimoto 1959, J. Fluid Mech. 5, 317; Yeh and Hummer 2004, J. Phys. Chem. B 108, 15873):
the momentum of the system is not driven, as in the example scripts, which remove the momentum of the fluid at every
step.  In a rectangular box dG is diagonal, by the reflection symmetry of the lattice of images, but its three
elements differ.  With

    C_a = -6 pi eta dG_aa        (a = x, y, z; an inverse length)

the mobilities and the diffusion coefficients are

    mu_a,PBC = mu_a,inf + dG_aa,       D_a,inf = D_a,PBC + k_B T C_a/(6 pi eta),

and the scalar D_inf is the mean of the three corrected components.  In a cubic box of side L, C_a = xi/L with
xi = 2.837297...  In a rectangular box C_a can be small, zero or negative: in a box elongated along z the particle
diffuses faster than in the infinite fluid along x and y once L_z/L_x exceeds about 2.79 (Kikugawa, Nakano and Ohara
2015, J. Chem. Phys. 143, 024507; Busch and Paschek 2023, J. Phys. Chem. B 127, 7983, who write C_a = zeta_a/L_a).

The correction is the leading hydrodynamic term of a large box.  It does not correct the direct interactions of a
molecule with its periodic images, changes of its conformation, or the effects of a lattice too coarse for the
particle; for the lattice Boltzmann fluid it holds when the box is many lattice spacings wide.

Computation: Ewald summation with Hasimoto's splitting, a Gaussian of variance s^2 per axis (s = 1/(sqrt(2) alpha)):

    eta dG_aa = (1/V) sum_{k != 0} (1 - k_a^2/k^2)(1 + k^2 s^2/2) exp(-k^2 s^2/2)/k^2
              + sum_{n != 0} R_aa(n) - alpha/(2 pi^(3/2)),

    8 pi R_aa(n) = erfc(alpha n)/n - (2 alpha/sqrt(pi)) exp(-alpha^2 n^2)
                   + (n_a^2/n^2) [erfc(alpha n)/n + (2 alpha/sqrt(pi)) exp(-alpha^2 n^2)],

with n the images of the origin and k the vectors of the reciprocal lattice.  The real-space kernel R integrates to
zero over space and the Fourier weight (1 + k^2 s^2/2) exp(-k^2 s^2/2) - 1 vanishes as k^4 at k = 0, so no
background term appears; the last term is the limit r -> 0 of the smoothed part of the kernel at n = 0, analytic,
which avoids subtracting two large numbers at a small r.  The result does not depend on alpha.  The sums are
computed in units of the cube root of the volume, so that the coefficients of boxes of the same shape scale as
C_a(lambda L) = C_a(L)/lambda, and both sums run over spheres, cut where their terms fall below 1e-18 of the
leading ones.  The tests agree with the published coefficients of Busch and Paschek within 1e-9 in zeta_a = C_a L_a,
for boxes with sides in ratios up to about 3, and with a second Ewald splitting within 1e-13 up to 1:2:7; for much
more elongated boxes this accuracy has not been verified.

    import finite_size
    finite_size.coefficients([20, 20, 40])                  # C_x, C_y, C_z in 1/nm
    finite_size.correction([20, 20, 40], 310, finite_size.dynamic_viscosity(0.696, 993.3))   # nm^2/ps

Units: lengths in nm, temperature in K, dynamic viscosity in Da/(nm ps) (OpenMM units; 1 mPa s = 602.214 Da/(nm ps)),
diffusion coefficients in nm^2/ps.
"""

import math

import numpy as np

BOLTZMANN = 0.00831446261815324                  # kJ/(mol K) = Da nm^2/(ps^2 K)
DALTON_PER_KG = 6.02214076e26
MPA_S = 1e-3*DALTON_PER_KG*1e-21                 # 1 mPa s in Da/(nm ps): 602.214...
CUBIC = 2.8372974794806                         # xi of the cubic box, C L (Hasimoto; Busch and Paschek 2023)
CUT = 6.5                                        # alpha n and k/(2 alpha) at the edge of the sums: exp(-42) < 1e-18


def _positive(value, name):
    """value as a float, if it is finite and positive; otherwise a ValueError that names it."""
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError('%s must be finite and positive, not %g' % (name, value))
    return value


def _sides(box):
    sides = np.asarray(box, dtype=float).reshape(-1)
    if sides.size == 1:
        sides = np.repeat(sides, 3)
    if sides.size != 3 or not np.all(np.isfinite(sides)) or np.any(sides <= 0):
        raise ValueError('the box takes one side or three sides, finite and positive, not %s' % (box,))
    return sides


def _lattice(spacings, radius):
    """The points m * spacings (m integer, m != 0) within the sphere of the given radius."""
    ranges = [np.arange(-int(radius/h), int(radius/h) + 1) for h in spacings]
    m = np.stack(np.meshgrid(*ranges, indexing='ij'), axis=-1).reshape(-1, 3)
    points = m*spacings
    keep = (points**2).sum(axis=1) <= radius**2
    keep &= np.any(m != 0, axis=1)
    return points[keep]


def reduced_coefficients(box, alpha=None, cut=CUT):
    """C_a V^(1/3) of the box (one side or three): the coefficients in units of the inverse cube root of the volume,
    which depend only on the shape of the box.  alpha (in units of V^(-1/3); default sqrt(pi), which balances the two
    sums) and cut (the edge of the sums, alpha n and k/(2 alpha)) are those of the Ewald sum; the result does not
    depend on alpha, and cut only fixes the neglected terms (exp(-cut^2) relative)."""
    sides = _sides(box)
    sides = sides/np.prod(sides)**(1/3)           # volume 1
    a = math.sqrt(math.pi) if alpha is None else _positive(alpha, 'the Ewald parameter alpha')
    cut = _positive(cut, 'the edge of the Ewald sums, cut')
    n = _lattice(sides, cut/a)
    r = np.sqrt((n**2).sum(axis=1))
    erfc = np.array([math.erfc(a*x) for x in r])
    gauss = 2*a/math.sqrt(math.pi)*np.exp(-(a*r)**2)
    real = ((erfc/r - gauss)[:, None] + (n/r[:, None])**2*(erfc/r + gauss)[:, None]).sum(axis=0)/(8*math.pi)
    k = _lattice(2*math.pi/sides, 2*a*cut)
    k2 = (k**2).sum(axis=1)
    weight = (1 + k2/(4*a*a))*np.exp(-k2/(4*a*a))/k2
    fourier = (weight[:, None]*(1 - k**2/k2[:, None])).sum(axis=0)    # volume 1
    eta_dG = fourier + real - a/(2*math.pi**1.5)
    return -6*math.pi*eta_dG


def coefficients(box, alpha=None, cut=CUT):
    """C_x, C_y, C_z (1/nm, or the inverse of the unit of box): D_a,inf = D_a,PBC + k_B T C_a/(6 pi eta)."""
    sides = _sides(box)
    return reduced_coefficients(sides, alpha, cut)/np.prod(sides)**(1/3)


def dynamic_viscosity(kinematic, density):
    """eta = rho nu in Da/(nm ps), from the kinematic viscosity (nm^2/ps) and the density (kg/m^3)."""
    kinematic = _positive(kinematic, 'the kinematic viscosity')
    density = _positive(density, 'the density')
    return kinematic*density*DALTON_PER_KG*1e-27


def correction(box, temperature, viscosity):
    """k_B T C_a/(6 pi eta) along x, y and z (nm^2/ps), to add to the diffusion coefficients measured in the box (nm,
    one side or three) at the temperature (K) in a fluid of dynamic viscosity eta (Da/(nm ps))."""
    temperature = _positive(temperature, 'the temperature')
    viscosity = _positive(viscosity, 'the viscosity')
    return BOLTZMANN*temperature*coefficients(box)/(6*math.pi*viscosity)
