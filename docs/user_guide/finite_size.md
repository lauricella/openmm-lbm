# Diffusion in a finite periodic box

A protein that diffuses in a periodic box moves the fluid, and the flow reaches it again through the periodic
images of the box. Its diffusion coefficient is therefore smaller than in an infinite fluid, by an amount that falls
as one over the size of the box. In a cubic box of side $`L`$ this is the correction of Yeh and Hummer
(J. Phys. Chem. B 108, 15873, 2004), from the periodic Stokes flow of Hasimoto (J. Fluid Mech. 5, 317, 1959):

```math
D_\infty = D_\mathrm{PBC} + \frac{k_BT\,\xi}{6\pi\eta L},\qquad \xi = 2.837297,
```

with $`\eta = \rho\nu`$ the dynamic viscosity. The formula is that of a continuous fluid: for the lattice fluid of
openmm-lbm it is expected to hold when the box is many lattice spacings wide and the molecule many spacings across.

## A rectangular box

In a box with sides $`L_x, L_y, L_z`$ the correction is different along each axis. The mobility tensor of a particle
in the periodic box is that of the infinite fluid plus

```math
\Delta G = \lim_{r\to 0}\left[G_\mathrm{PBC}(\mathbf r) - G_\infty(\mathbf r)\right],
```

the difference between the periodic Oseen tensor with zero mean flow (the wave vector $`\mathbf k = 0`$ excluded:
the momentum of the system is not driven, and the example scripts remove the momentum of the fluid at every step) and
the Oseen tensor of the infinite fluid. In a rectangular box $`\Delta G`$ is diagonal, but its three elements
differ. With $`C_\alpha = -6\pi\eta\,\Delta G_{\alpha\alpha}`$, an inverse length,

```math
\mu_{\alpha,\mathrm{PBC}} = \mu_{\alpha,\infty} + \Delta G_{\alpha\alpha},\qquad
D_{\alpha,\infty} = D_{\alpha,\mathrm{PBC}} + \frac{k_BT\,C_\alpha}{6\pi\eta},
```

and the scalar coefficient of the infinite fluid is the mean of the three corrected components. In a cube
$`C_x = C_y = C_z = \xi/L`$. In an elongated box $`C_\alpha`$ is smaller along the short sides and becomes zero, then
negative: in a box with $`L_x = L_y`$ and $`L_z/L_x = 2.7933596497`$ the diffusion along $`x`$ and $`y`$ is that of
the infinite fluid, and beyond that ratio it is faster (Kikugawa, Nakano and Ohara, J. Chem. Phys. 143, 024507,
2015; Busch and Paschek, J. Phys. Chem. B 127, 7983, 2023, who write $`C_\alpha = \zeta_\alpha/L_\alpha`$). Using the
cubic formula with $`L = V^{1/3}`$ in such a box is wrong.

The coefficients depend only on the shape of the box and scale as $`C_\alpha(\lambda L) = C_\alpha(L)/\lambda`$.
[`examples/cocomo/finite_size.py`](../../examples/cocomo/finite_size.py) computes them by Ewald summation, with
the analytic limit $`r\to 0`$ (no subtraction at a small distance), independently of the Ewald parameter. Its tests
check the cubic constant, the boxes of Busch and Paschek (2023, 2024) within $`10^{-9}`$ in $`\zeta_\alpha`$, a second
Ewald splitting and the isotropic sum of Yeh and Hummer for the mean of the three components. The agreement within
$`10^{-9}`$ is verified for the boxes of those papers, with sides in ratios up to about 3, and the agreement between
the two splittings up to 1:2:7; it is not guaranteed for much more elongated boxes.

| Box (nm) | $`C_x`$, $`C_y`$, $`C_z`$ (1/nm) | correction of $`D_x`$, $`D_y`$, $`D_z`$ in water at 310 K, $`\eta`$ = 0.691 mPa s (nm²/ns) |
|---|---|---|
| 20 x 20 x 20 | 0.1419, 0.1419, 0.1419 | 0.0466, 0.0466, 0.0466 |
| 20 x 20 x 40 | 0.0623, 0.0623, 0.1462 | 0.0205, 0.0205, 0.0480 |
| 20 x 40 x 40 | 0.0350, 0.0925, 0.0925 | 0.0115, 0.0304, 0.0304 |
| 40 x 40 x 40 | 0.0709, 0.0709, 0.0709 | 0.0233, 0.0233, 0.0233 |

## Applying it

`msd.py` fits the diffusion coefficients of the centre of mass (`<prefix>_com.txt`, not wrapped into the box, so
that a protein that crosses a face of any box keeps a continuous trajectory) and, with `--finite-size`, adds the
correction of each axis:

```bash
python $EX/cocomo/msd.py sod1_lb_on_centered_fluct_com.txt --finite-size --box 15 15 30 \
    --temperature 310 --viscosity 0.696 --density 993.3        # or --dynamic-viscosity 0.691 (mPa s)
```

It prints the measured $`D`$ and $`D_x, D_y, D_z`$ first, as without the option, then the coefficients
$`C_\alpha`$ (and $`\zeta_\alpha = C_\alpha L_\alpha`$), the correction of each component, the corrected components
and their mean. The measured values are never replaced.

The functions of [`examples/cocomo/finite_size.py`](../../examples/cocomo/finite_size.py) can be imported from
another script (it needs only NumPy); `box` is one side (a cubic box) or the three sides, in nm:

- `coefficients(box)`: $`C_x, C_y, C_z`$ in 1/nm (the inverse of the unit of `box`);
- `reduced_coefficients(box, alpha=None, cut=6.5)`: $`C_\alpha V^{1/3}`$, which depend only on the shape of the box.
  `alpha` is the Ewald parameter in units of $`V^{-1/3}`$ (default $`\sqrt\pi`$, which balances the two sums) and
  `cut` the edge of the sums, $`\alpha n`$ and $`k/(2\alpha)`$ (the neglected terms are below $`e^{-\mathrm{cut}^2}`$
  relative); the result does not depend on `alpha`. `coefficients()` takes the same two arguments;
- `dynamic_viscosity(kinematic, density)`: $`\eta = \rho\nu`$ in Da/(nm ps), from the kinematic viscosity in nm²/ps
  and the density in kg/m³, the inputs of the scripts;
- `correction(box, temperature, viscosity)`: $`k_BT C_\alpha/(6\pi\eta)`$ along $`x`$, $`y`$ and $`z`$ in nm²/ps, to
  add to the diffusion coefficients measured in the box, at the temperature in K and with the dynamic viscosity
  $`\eta`$ in Da/(nm ps).

A value that is not finite and positive is an error.

## What it does not correct

The correction is the leading hydrodynamic term of a large box. It does not correct:

- the direct interactions of a molecule with its own periodic images (the scripts warn when the starting structure
  may meet them: [rectangular boxes](../../examples/README.md#rectangular-boxes));
- changes of the conformation of the molecule with the size or the shape of the box;
- the effects of a lattice too coarse for the molecule, or a box only a few lattice spacings wide;
- the rotational diffusion, whose finite-size correction is not included.
