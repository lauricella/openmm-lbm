# Model, units and conventions

This document describes the physics implemented by `LBMForce`, the conversion between OpenMM and
lattice units, and the conventions every platform must follow. Every section is implemented on all
platforms.

## 1. Fluid model (implemented on all platforms)

The fluid is a D3Q19 lattice Boltzmann model, weakly compressible:

- moment 0 is the density, $`\rho = \sum_i f_i`$;
- moment 1 is the momentum, $`\mathbf j = \rho\mathbf u = \sum_i \mathbf c_i f_i`$ (the arrays of the plugin store
  $`\mathbf j`$, not $`\mathbf u`$);
- the equilibrium is the second-order Hermite expansion

  $`\displaystyle f_i^{\mathrm{eq}}(\rho, \mathbf u) = w_i\,\rho\left[1 + \frac{\mathbf c_i\cdot\mathbf u}{c_s^2} +
  \frac{(\mathbf c_i\cdot\mathbf u)^2}{2c_s^4} - \frac{\mathbf u\cdot\mathbf u}{2c_s^2}\right],\qquad c_s^2 = \frac13.`$

  Here $`c_s`$ is the speed of sound of the lattice: $`c_s^2 = 1/3`$ in lattice units, everywhere in this document.

**Collision: regularized, with Guo forcing [1, 2].** With the force density $`\mathbf F`$ acting on a node
during the step, the scheme is the BGK update with Guo forcing,

```math
f_i(\mathbf x + \mathbf c_i, t + 1) = f_i + \omega\bigl(f_i^{\mathrm{eq}}(\rho, \mathbf u^{*}) - f_i\bigr) +
\Bigl(1 - \frac{\omega}{2}\Bigr) S_i,
```

written in the regularized form used by accLB and LBFAST [3, 4], which apply it to an incompressible model with a
pressure-based equilibrium; here the equilibrium is the weakly compressible one above. With the non-equilibrium
part defined as $`f_i^{\mathrm{neq}} = f_i - f_i^{\mathrm{eq}}(\rho, \mathbf u^{*}) + \tfrac12 S_i`$, the update reads
$`f_i^{\mathrm{eq}} + (1 - \omega)\, f_i^{\mathrm{neq}} + \tfrac12 S_i`$, and the regularized collision keeps only the
second-order Hermite part of $`f^{\mathrm{neq}}`$. The post-collision populations are

```math
f_i^{*} = f_i^{\mathrm{eq}}(\rho, \mathbf u^{*}) + (1 - \omega)\, f_i^{\mathrm{neq,reg}} + \tfrac12 S_i,
```

where:

- $`\mathbf F = \rho\mathbf g`$ for a body acceleration $`\mathbf g`$ (lattice units); the coupling forces are added
  to it;
- $`\mathbf u^{*} = (\mathbf j + \mathbf F/2)/\rho`$ is the velocity shifted by half a force;
- $`S_i = w_i\left[(\mathbf c_i - \mathbf u^{*})/c_s^2 +
  (\mathbf c_i\cdot\mathbf u^{*})\,\mathbf c_i/c_s^4\right]\cdot\mathbf F`$ is the Guo source;
- $`f_i^{\mathrm{neq,reg}} = \frac{w_i}{2c_s^4}\, H^{(2)}(\mathbf c_i) : \Pi^{\mathrm{neq}}`$ is rebuilt from the
  second-order non-equilibrium Hermite coefficient $`\Pi^{\mathrm{neq}} = \sum_i H^{(2)}(\mathbf c_i)\, f_i^{\mathrm{neq}}`$
  (the non-equilibrium stress), with the second-order Hermite polynomial
  $`H^{(2)}(\mathbf c) = \mathbf c\,\mathbf c - c_s^2 I`$. In $`f^{\mathrm{neq,reg}}`$ the $`-c_s^2 I`$ part gives the
  term $`-c_s^2\,\mathrm{tr}(\Pi^{\mathrm{neq}})`$, without which $`f^{\mathrm{neq,reg}}`$ would carry mass.

**The definition of $`\Pi^{\mathrm{neq}}`$ includes the second Hermite moment of $`\tfrac12 S_i`$.** Because
$`f^{\mathrm{neq}}`$ contains $`\tfrac12 S_i`$, $`\Pi^{\mathrm{neq}}`$ holds half of the second moment of the forcing,
$`\sum_i H^{(2)}(\mathbf c_i)\, S_i = \mathbf u^{*}\mathbf F + \mathbf F\mathbf u^{*}`$. In the second moment of the
update the forcing then enters with $`(1 - \omega)/2 + 1/2 = 1 - \omega/2`$, the weight of the BGK form [2], and the
regularized update has the same density, momentum and second moment as the BGK update. Without the half forcing in
$`\Pi^{\mathrm{neq}}`$, the second moment would receive the forcing with weight 1/2 instead of $`1 - \omega/2`$. In
the first moment $`f^{\mathrm{neq,reg}}`$ has no part, $`f^{\mathrm{eq}}(\rho, \mathbf u^{*})`$ gives
$`\mathbf j + \mathbf F/2`$ and $`\tfrac12 S_i`$ gives $`\mathbf F/2`$: the momentum increases by exactly
$`\mathbf F`$ per step, at every relaxation time [3, 4].

**How the plugin computes $`\Pi^{\mathrm{neq}}`$.** The moments of a node are computed before the coupling forces of the step are known (the coupling comes after them, section 2), with the
equilibrium at the unshifted velocity:

```math
\Pi^{\mathrm{neq}} = \sum_i H^{(2)}(\mathbf c_i)\,\bigl(f_i - f_i^{\mathrm{eq}}(\rho, \mathbf j/\rho)\bigr).
```

The terms linear in $`\mathbf F`$ cancel between the shifted equilibrium and $`\tfrac12 S_i`$ in the coefficient
defined above, since
$`\sum_i H^{(2)}(\mathbf c_i)\, f_i^{\mathrm{eq}}(\rho, \mathbf j/\rho) =
\sum_i H^{(2)}(\mathbf c_i)\bigl(f_i^{\mathrm{eq}}(\rho, \mathbf u^{*}) - \tfrac12 S_i\bigr) + \mathbf F\mathbf F/(4\rho)`$,
so that this $`\Pi^{\mathrm{neq}}`$ is that coefficient minus $`\mathbf F\mathbf F/(4\rho)`$. The difference is
quadratic in the force: it changes the post-collision second moment by $`-(1 - \omega)\,\mathbf F\mathbf F/(4\rho)`$
and leaves the zeroth and first moments of the collision unchanged. These identities were checked in exact rational
arithmetic on the D3Q19 lattice, with random populations off equilibrium and random forces. In
$`\Pi^{\mathrm{neq}}`$ the $`-c_s^2 I`$ part of $`H^{(2)}`$ does not contribute, because the equilibrium has the
same density as the populations and $`\sum_i (f_i - f_i^{\mathrm{eq}}) = 0`$: $`\Pi^{\mathrm{neq}}`$ is also the
plain second moment of $`f - f^{\mathrm{eq}}`$. The plugin sums $`H^{(2)}(\mathbf c_i)\,(f_i - f_i^{\mathrm{eq}})`$
with the whole polynomial; the two sums differ only by rounding.

The forcing is checked by the Poiseuille flows driven by a body force, between bounce-back walls and between
regularized walls, whose steady profiles match the exact solutions of the scheme (`docs/validation.md`, Fluid on its
own, and Walls and open faces).

**Relaxation and streaming.** The relaxation frequency is $`\omega = 1/\tau`$, with
$`\tau = 3\nu\,\Delta t/\Delta x^2 + 1/2`$.

**Velocity of the fluid.** `getFluidFields()` reports $`\mathbf u = (\mathbf j + \mathbf F/2)/\rho`$, the velocity
of the forced model, with $`\mathbf F`$ from the body acceleration.

The update is thread-safe and uses a single copy of the populations:

1. A first kernel computes $`\rho`$, $`\mathbf j`$ and $`\Pi^{\mathrm{neq}}`$ at every node from its populations.
2. A second kernel reads these moments at a node, with the force density of the node and, with a fluctuating
   fluid, its random numbers, and writes the 19 post-collision populations to the neighbouring nodes (push
   streaming).

Each population of the destination is written by exactly one thread. The removal of the fluid momentum and the
coupling of the particles sit between the two kernels (section 2, Order in the lattice step); on the CUDA, OpenCL
and HIP platforms the sums of the removal are reduced in two stages
(by work group, then over the work groups in a fixed order), without atomic operations, so that runs are
reproducible. The kernels of these platforms (`platforms/common/src/kernels/lbmFluid.cc`) repeat the
arithmetic of the Reference platform, and without random numbers they differ from it only by rounding: in double and
mixed precision because the GPU compilers contract multiplications and additions into fused multiply-adds, in single
precision because the fluid is also stored in float. With a fluctuating fluid the random numbers come from different
generators (OpenMM's on these platforms, the generator of the force on the Reference platform, section 2), and the
platforms agree statistically.

### Solid nodes and walls

`setSolidNodes()` marks lattice nodes as solid walls at run time; an empty list (the default) is a fully
periodic fluid. `setWallScheme()` chooses the boundary condition of the fluid at the solid nodes: the
halfway bounce-back (`BounceBack`, the default, described first) or the regularized wall
(`Regularized`, described below).
- Solid nodes hold no fluid: their populations start at zero, they have no moments and no collision, and
  they do not enter the removal of the fluid momentum.
- A population that the fluid node $`\mathbf x`$ sends towards a solid node $`\mathbf x + \mathbf c_q`$ comes back
  to $`\mathbf x`$ with the opposite velocity: $`f_{\mathrm{opp}(q)}(\mathbf x, t + 1) = f_q^{*}(\mathbf x, t)`$,
  where $`f_q^{*} = f_q^{\mathrm{eq}}(\rho, \mathbf u^{*}) + (1 - \omega)\, f_q^{\mathrm{neq,reg}} + S_q/2`$, plus
  the random part $`\xi_q`$ with a fluctuating fluid (section 7), is the post-collision population of $`\mathbf x`$.
  This halfway bounce-back places the wall halfway between the fluid and the solid node and conserves the mass of
  the fluid.
- With the regularized collision $`f_q^{*}`$ depends only on the moments $`\rho`$, $`\mathbf j`$ and
  $`\Pi^{\mathrm{neq}}`$ of $`\mathbf x`$, its force and its random part, so the population that arrives from the
  wall is the population that $`\mathbf x`$ rebuilds from its own moments for the direction towards the wall, put in
  the opposite direction. The code does exactly this at the fluid nodes next to the walls: the collision and the
  streaming write $`f_q^{*}(\mathbf x)`$ into the solid node $`\mathbf x + \mathbf c_q`$, then each of these nodes
  copies it into its own population along $`-\mathbf c_q`$. A node reads only the populations that it wrote into the
  solid nodes and writes only its own populations that come from the wall, so on the parallel platforms no two
  threads touch the same value. The copy left in the solid node gives the momentum exchanged with the wall.
- Only the links from fluid nodes to solid nodes that do not cross an open face are used (an open face is not a
  wall: section 1, Open faces). Nothing streams between two solid nodes, and the momentum exchange is summed over
  the solid nodes in the order of the list, so that the GPU platforms, which process the nodes in parallel, give
  the same wall force as the Reference platform (the populations do not depend on this order).
- Up to version 0.2.1 the copy was done by the solid nodes, one thread per solid node writing into its fluid
  neighbours. The two forms move the same values, and they give the same results bit for bit on all platforms
  and precisions (`docs/validation.md`, Walls).

**Exact Poiseuille flow with bounce-back.** The regularized collision relaxes the non-equilibrium stress with
$`\omega`$ and all the ghost moments with frequency 1 (section 7), as the collision operator of Ladd [9], whose
kinetic modes have the eigenvalue -1 ([32], section 4.2). For a channel between the walls of the solid plane $`j = 0`$
(the lattice is periodic, so the plane bounds the channel on both sides) driven by a body acceleration $`g`$, the
steady profile of the scheme, with the velocity $`\mathbf u = (\mathbf j + \mathbf F/2)/\rho`$ taken in the middle of
the forcing, is exactly, in lattice units,

```math
u(y) = \frac{g}{2\nu}\left(y - \tfrac12\right)\left(n_y - \tfrac12 - y\right) + \frac{g\,(8\tau - 7)}{8\,(\tau - 1/2)}.
```

The curvature is the exact one for every $`\tau`$; the second term is a uniform velocity offset that shifts the
effective wall by $`(7 - 8\tau)/(12H)`$ to first order in $`1/H`$, with $`H = n_y - 1`$, and vanishes at
$`\tau = 7/8`$, as found by Ladd and Verberg for the same operator with the velocity taken in the middle of the forcing
step ([32], eqs. 64 and 65: slip coefficient $`(8\tau - 7)/3`$, and displacement of the boundary $`-b\,\Delta x^2/(4L)`$
for small displacements; with the velocity taken before the force it vanishes at $`\tau = 5/4`$, eq. 61, and after it
at $`\tau = 3/4`$, which follows from eq. 62). The validation tests check this profile to 1e-9 in double and mixed
precision, 5e-5 in single precision (`docs/validation.md`).

**Force on the walls: momentum exchange.** The momentum that the fluid gives to the solid nodes is
measured with the momentum exchange method of Ladd [9, 10] ([11], section 5.4.3.1, eqs. 5.79 and
5.80).
- On every boundary link, from a fluid node $`\mathbf x_f`$ to a solid node
  $`\mathbf x_s = \mathbf x_f + \mathbf c`$, the population $`f`$ that streams into the wall along $`\mathbf c`$
  comes back along $`-\mathbf c`$. The wall at rest receives the momentum
  $`f\mathbf c - f(-\mathbf c) = 2f\mathbf c`$.
- The sum over all boundary links, times $`m_c\,\Delta x/\Delta t`$, is the momentum given to the walls in one step.
- On the CUDA, OpenCL and HIP platforms one thread per solid node computes the part of the deviations,
  $`-2\sum \mathbf c_q (f - w)`$, with $`\mathbf c_q`$ pointing from the solid node to its fluid neighbour, and the
  host sums it over the solid nodes in the order of the list. The part of the weights, $`-2\sum \mathbf c\, w`$, is
  the static pressure: it depends only on the geometry and is computed once, in double precision. Kept apart, it
  does not hide the hydrodynamic part in single precision.
- The coupled particles also exchange momentum with the walls. The reaction $`-\mathbf F`$ of a particle whose
  nearest node is solid goes to the wall, and the reflection of a particle gives the wall the momentum
  $`2m\mathbf v`$. On the GPU platforms each particle stores its contribution of the last step (with the centred
  drag the reaction $`-\mathbf S`$ of a solid node is stored with the first particle of the node), and the host sums
  them in particle order.

`getWallForce()` returns the momentum transferred to the walls during the last lattice step, the sum of these
contributions, divided by the duration $`\Delta t`$ of the step: the force $`\mathbf F_{\mathrm{wall}}`$ that fluid and
particles exert on the walls. The walls are fixed and have no momentum of their own that evolves, so this force does
not enter a conservation law but the momentum balance of particles and fluid. With $`\mathbf P`$ the momentum of the
particles plus the lattice momentum of the fluid, the sum of $`\mathbf j\,\Delta x^3`$ over the fluid nodes with
$`\mathbf j = \sum_i \mathbf c_i f_i`$ the momentum of the populations stored at the end of the step, and
with the removal of the fluid momentum switched off (section 2), every step gives

```math
\mathbf P(t + \Delta t) - \mathbf P(t) = \mathbf I_{\mathrm{ext}} - \mathbf F_{\mathrm{wall}}\,\Delta t
- \mathbf I_{\mathrm{open}},
```

where $`\mathbf I_{\mathrm{ext}}`$ is the impulse exchanged with the outside in the step: the body force,
$`M\mathbf g\,\Delta t`$ with $`M`$ the mass of the fluid, the sum of the other forces of the System on the particles
(zero for internal forces, not for an external field or a wall potential) times $`\Delta t`$, and the changes of the
velocities made by a thermostat of OpenMM. $`\mathbf I_{\mathrm{open}}`$ is the momentum that leaves through the open
faces, which the plugin does not compute. The hydrodynamic momentum of the fluid returned by `getFluidFields()`, the
sum of $`\rho\mathbf u\,\Delta x^3`$ with $`\rho\mathbf u = \mathbf j + \rho\mathbf g\,\Delta t/2`$, differs from the
lattice momentum by $`M\mathbf g\,\Delta t/2`$. The difference cancels in the change from one step to the next when
the mass and the acceleration are constant, so that the balance holds for the hydrodynamic momentum too, but not
necessarily with open faces, through which the mass of the fluid changes. In a steady channel flow without coupled
particles the force on the walls equals the body force on the fluid (`docs/validation.md`).

**Regularized walls** (`setWallScheme(Regularized)`). The fluid nodes next to the solid nodes, the
boundary nodes, rebuild the populations that would come from the solid nodes as those of a node of fluid at
rest placed on the solid node.
- After the streaming, the populations of a boundary node $`\mathbf x`$ that come from a solid node (direction $`q`$
  with $`\mathbf x - \mathbf c_q`$ solid) are unknown. Each of them is set to the post-collision population that a
  node at $`\mathbf x - \mathbf c_q`$ with the moments of $`\mathbf x`$, except a velocity of zero, would send along
  $`\mathbf c_q`$:

  $`\displaystyle f_q(\mathbf x) = f_q^{\mathrm{eq}}(\rho_b, \mathbf 0) + (1 - \omega)\,
  f_q^{\mathrm{neq,reg}}\bigl(\Pi^{\mathrm{neq}}(\mathbf x)\bigr) + \tfrac12 S_q(\mathbf 0, \rho_b\mathbf g) + \xi_q,`$

  with $`\Pi^{\mathrm{neq}}(\mathbf x)`$ the non-equilibrium stress of $`\mathbf x`$ in this step, $`S_q`$ the Guo
  term of the body force and, with a fluctuating fluid, $`\xi_q`$ the random part of a node with the density of
  $`\mathbf x`$, drawn for $`\mathbf x`$ before the mass balance below, and correlated with the
  random part of the collision of $`\mathbf x`$ (section 7). The known populations
  of $`\mathbf x`$, and its collision, are those of any fluid node.
- This reconstruction, shared by the regularized walls and the open faces (below), extends the thread-safe boundary
  condition of Montessori et al. [25] and Lauricella et al. [24], given in its general Hermite form by eq. A5 of the
  appendix of [24] (the Hermite form of their eq. A4): the non-equilibrium extrapolation of Guo, Zheng and Shi [26],
  in which a node on the boundary sends into the fluid the equilibrium at the imposed values plus $`(1 - \omega)`$
  times the non-equilibrium part of the neighbouring fluid node (their eqs. 9, 20 and 21), with that non-equilibrium
  part rebuilt by Hermite projection from the moments of the fluid node instead of the whole
  $`f - f^{\mathrm{eq}}`$, and only for the unknown populations. Eq. A5 sums the non-equilibrium Hermite terms over
  their orders, and the D3Q27 model of [24] keeps them up to the third order; here the sum is truncated at the second
  order, the term of $`\Pi^{\mathrm{neq}}`$, as in the collision (above). The plugin applies it after the streaming at
  the fluid node $`\mathbf x`$ itself, the neighbouring fluid node of eq. A5, which rebuilds the populations it
  receives from the solid nodes with its own stress.
  - From the thread-safe condition come the equilibrium at the imposed values, the extrapolated non-equilibrium part
    in its Hermite projection and the reconstruction of the unknown populations alone.
  - The plugin adds the Guo term of the body force, the random part of a fluctuating fluid (section 7), $`\rho_b`$
    from the mass balance below instead of the density of the fluid node taken in [26] (the walls then conserve the
    mass exactly), and on the open faces the mass balance with the inflow of the `Velocity` faces and the velocity of
    the `Density` faces, along the face that of $`\mathbf x`$ and across it filtered in time (Open faces, below).

  Like the other schemes of this family (wet-node schemes, section 5.3.4 of [11]) it puts the boundary on the node
  where the imposed values are taken. A Poiseuille flow is exact only at $`\tau = 1`$, where the stress copied from
  $`\mathbf x`$ is multiplied by $`1 - \omega = 0`$ (below). The halfway bounce-back, also local and thread-safe,
  does not belong to this family: it returns the populations sent into the walls and rebuilds none.
- The density $`\rho_b`$ follows from the mass balance of the rebuilt links: their populations carry, in total, the
  mass that $`\mathbf x`$ sent into the solid nodes in this streaming (stored in the solid node
  $`\mathbf x - \mathbf c_q`$, direction opposite to $`q`$). The mass of the fluid is therefore conserved exactly,
  as with bounce-back. The balance is linear in $`\rho_b`$ and is solved for $`\rho_b - 1`$, so that small
  deviations keep their precision.
- With the density of $`\mathbf x`$ in place of $`\rho_b`$ (the reconstruction alone) the mass changes in unsteady
  flows, by 2e-5 in a decaying flow around a block, and with fluid fluctuations it falls steadily: the populations
  that leave towards the wall carry the mean of the quadratic term
  $`w_q\,\rho\,\bigl(4.5\,(\mathbf c_q\cdot\mathbf u)^2 - 1.5\,u^2\bigr)`$ of the velocity fluctuations, about
  $`k_BT/2`$ per node and step next to a plane wall (more at edges and corners), which the rebuilt populations, at zero
  velocity, do not return. In a test at $`k_BT = 1/3000`$
  the fluid lost 5% of its mass in 1000 steps and 49% in 10000 (`docs/validation.md`). The mass balance removes
  this.
- The wall lies on the solid nodes: the populations that arrive at $`\mathbf x`$ are those of a node at rest on the
  solid node, while with bounce-back they are the populations of $`\mathbf x`$ itself, sent back, and the wall is
  halfway. In the channel of the solid plane $`j = 0`$ of a periodic lattice the walls are on $`j = 0`$ and
  $`j = n_y`$, half a node further out than with bounce-back on each side. Starting from either of the two parabolas
  (zero on the solid nodes or halfway), the fluid next to the wall moves to the profile of its scheme in about a
  thousand steps.
- Each boundary node reads only its own populations and moments and the solid slots that it wrote itself
  in the streaming, and writes only its own unknown populations, so the scheme is local and thread-safe: on
  the CUDA, OpenCL and HIP platforms one thread per boundary node rebuilds it (kernel `applyBoundaries`),
  after the streaming, with the arithmetic of the Reference platform, and every platform finds the boundary
  nodes with the same code (`openmmapi/include/internal/LBMBoundaries.h`). A solid layer one node thick is
  allowed: the boundary nodes on both sides rebuild the populations that would come from it.
- The boundary nodes are fluid nodes in everything else: they enter the removal of the fluid momentum, and
  the reaction of a coupled particle whose nearest node is a boundary node acts on the fluid.
- An alternative, tried and left out, is the local regularized boundary condition of Latt [20, 21] (section 5.2 of [20];
  "BC3" of Malaspinas [22]), which rebuilds all 19 populations of the boundary node with the velocity of the wall
  imposed on the node. It put the wall on the boundary nodes, and next to it the fluctuations were 3 to 9% below
  equilibrium (momentum normal to the wall 0.910 on the first node): imposing $`\mathbf u = 0`$ on the node removes its
  momentum fluctuations in every step without returning them. The scheme above is used instead.

**Exact Poiseuille flow with regularized walls.** In the channel above, driven by $`g`$, the steady profile of the
scheme is exactly, in lattice units,

```math
u(y) = \frac{g}{2\nu}\, y\,(n_y - y) + \frac{3g\,(\tau - 1)}{\tau - 1/2}
```

at every fluid node, with the walls on the solid nodes $`y = 0`$ and $`y = n_y`$, and the density uniform. The
second term is a slip that vanishes at $`\tau = 1`$: there the populations rebuilt from the moments of $`\mathbf x`$
are exactly those of the node on the wall. Otherwise it comes from the stress of $`\mathbf x`$ copied to the node on
the wall, and shifts the wall towards the fluid by $`2(1 - \tau)/n_y`$ nodes to first order, 0.06 nodes at
$`\tau = 0.6`$ and -0.08 at $`\tau = 1.5`$ with $`n_y = 13`$. The validation tests check the profile to 1e-9 in double
and mixed precision, 5e-5 in single precision.

**Which wall to choose.** Both are second order and conserve mass exactly. Differences:
- Where the wall is: halfway between the fluid and the solid nodes with bounce-back (exact Poiseuille flow at
  $`\tau = 7/8`$), on the solid nodes with regularized walls (exact at $`\tau = 1`$).
- With fluid fluctuations bounce-back walls are in exact thermal equilibrium with the fluid within the linearized
  model: bounce-back permutes the populations and keeps the Gaussian equilibrium state, so the fluctuations of all
  modes keep their equilibrium variance next to the walls. Regularized walls are in exact thermal equilibrium within
  the linearized model too, with the random part of their rebuilt populations of section 7 (version 0.5.0), for
  $`0.586 \le \tau \le 3.41`$; up to
  version 0.4.0 the momentum along the wall of the boundary node was 3 to 4% low and some stress and ghost modes
  up to 9% low ($`\tau = 0.8`$, `docs/validation.md`).
- With `Density` faces (below) bounce-back walls let a spurious staggered mode survive, which the `Density`
  faces damp.

**Force on the walls with regularized walls.** On each link from a boundary node $`\mathbf x`$ to a solid node the
wall receives the momentum of the population that $`\mathbf x`$ sent into it and gives that of the population
rebuilt in its place: $`-\mathbf c_q\,(f_{\mathrm{sent}} + f_q)`$ for the direction $`q`$ with
$`\mathbf x - \mathbf c_q`$ solid, with the full populations $`f = (f - w) + w`$. The reactions of particles whose
nearest node is solid are added as with bounce-back. With it the momentum balance of the fluid,
$`\mathbf P(t + \Delta t) - \mathbf P(t) = (M\mathbf g - \mathbf F_{\mathrm{wall}})\,\Delta t`$, holds at every
step, as with bounce-back, when no coupled particle acts on the fluid nodes and there are no open faces (the reactions
of the particles and the flows through the faces add their own terms). On the CUDA, OpenCL and HIP platforms each
boundary node stores the part of the
deviations $`f - w`$, the host sums it in the order of the boundary nodes, and the part of the weights $`w`$,
$`-2\,\mathbf c_q w_q`$ per link, which depends only on the geometry, is computed once in double precision.

### Open faces

By default the box is periodic. `setFaceBoundary(face, type)` makes a face of
the box open: `Velocity` (the fluid beyond the face has the velocity set with `setFaceVelocity()`: an inlet,
an outlet or a moving wall), `Density` (the fluid beyond the face has the density, that is the pressure
$`p = c_s^2\rho`$, set with `setFaceDensity()`) or `DensityVelocity` (the fluid beyond the face has both). The two
faces perpendicular to an axis must be both periodic or both open, in any combination of `Velocity`, `Density` and
`DensityVelocity`, and an open axis needs at least 3 nodes. The six faces have independent velocities and
densities.
- The nodes on an open face ($`i = 0`$ for `XMin`, $`i = n_x - 1`$ for `XMax`, and so on) are boundary nodes: the
  populations that would come from beyond the face are unknown, and the populations that leave through the face are
  lost. As for the regularized walls (the thread-safe boundary condition of [24, 25]), each unknown population is
  the one that a node beyond the face, at $`\mathbf x - \mathbf c_q`$, would send, with the moments of $`\mathbf x`$
  except the one that the face imposes:

  $`\displaystyle f_q(\mathbf x) = f_q^{\mathrm{eq}}(\rho_b, \mathbf u_b) + (1 - \omega)\,
  f_q^{\mathrm{neq,reg}}\bigl(\Pi^{\mathrm{neq}}(\mathbf x)\bigr) + \tfrac12 S_q(\mathbf u_b, \rho_b\mathbf g) +
  \xi_q,`$

  with, for a fluctuating fluid, a random part drawn for the node (on `DensityVelocity` faces correlated with the
  random part of the collision of the node, section 7). The known populations, and the
  collision of the face node, are those of any fluid node.
- The imposed velocity holds on the nodes beyond the face, one node outside the box (as the wall of the
  regularized walls lies on the solid nodes), and so does the density of a `DensityVelocity` face: a Couette flow
  between a face at rest and a face moving with $`U`$ is $`u(z) = U\,(z + 1)/(n_z + 1)`$, exactly, and a Poiseuille
  flow between two `Velocity` faces at rest vanishes at $`z = -1`$ and $`z = n_z`$ at $`\tau = 1`$, with the slip of
  the regularized walls otherwise. The density of a `Density` face holds closer to the face node, because of the time
  filter of its velocity across the face (below): in a fluid at rest between bounce-back walls whose body force is
  balanced by the densities of two open faces along a box of 16 nodes, the hydrostatic balance is over 17 nodes with
  `DensityVelocity` faces and over 15.6 nodes with `Density` faces, at $`\tau = 0.6`$, 1 and 1.5.
- On a `Velocity` face $`\mathbf u_b`$ is the velocity of the face, and $`\rho_b`$ follows from the mass balance of
  the rebuilt links: their populations carry the populations that arrived at $`\mathbf x`$ moving out of the face,
  plus the inflow $`6\,w_q\,\rho_b\,\mathbf c_q\cdot\mathbf u_b`$ (Zou and He [23]; eq. 5.3 of Latt [20]); links
  whose opposite direction is unknown too (edges and corners) do not count. With the density of $`\mathbf x`$
  instead, a fluctuating fluid between two `Velocity` faces lost its mass as next to the walls (the mean density
  fell to 0.40 in 10000 steps); with the balance it stays within 2e-4.
- On a `Density` face $`\rho_b`$ is the density of the face, the velocity along the face is that of $`\mathbf x`$,
  and the velocity across it is filtered in time (below). The velocity of $`\mathbf x`$ is
  $`(\mathbf j + \rho\mathbf g/2)/\rho`$, the one of `getFluidFields()`: it leaves out the reaction of the coupled
  particles whose nearest node is $`\mathbf x`$, since the rebuilt populations are those of a node beyond the face,
  on which the particles do not act (their reaction acts on $`\mathbf x`$ through its own collision), and the Guo
  term of the rebuilt populations has the body force only. Up to version 0.3.0 the Reference platform included that
  reaction, unlike the other platforms; the two have agreed since then (`test_coupling_agrees_with_reference`, case
  `faces`).
- On a `DensityVelocity` face (version 0.5.0) $`\rho_b`$ and $`\mathbf u_b`$ are both those of the face: the
  rebuilt populations are those of a `Velocity` face with the density of the face instead of the mass balance, or
  those of a `Density` face with the velocity of the face instead of the filtered one. The face then fixes the
  populations that enter the box, not the density and the velocity of its nodes, which also receive the populations
  from inside. When the two values agree with the flow inside, they hold one node beyond the face as on the other
  faces: a Couette flow between two `DensityVelocity` faces at the density of the fluid at rest is linear to 1e-14,
  and a fluid at rest between two `DensityVelocity` faces with the same density and velocity reaches the uniform
  flow with those values. When they do not, the flow inside decides: with a `DensityVelocity` inlet at the density
  $`\rho_b`$ and the velocity $`u_b`$ across the face and a `Density` outlet at another density, the steady flow
  (without walls) is uniform with the density $`\rho`$ of the outlet and the velocity $`u`$ at which the populations
  that enter, $`\sum_{c_{q,n} = 1} f_q^{\mathrm{eq}}(\rho, u) = \rho\,(1 + 3u + 3u^2)/6`$, are those of the face,
  $`\rho_b\,(1 + 3u_b + 3u_b^2)/6`$ (0.013356 for $`\rho_b = 1.01`$, $`u_b = 0.01`$ and $`\rho = 1`$, as measured).
  No balance ties what enters to what arrives, as the mass balance does on a `Velocity` face: the face is a
  reservoir.
- **Staggered mode.** For any lattice whose velocities have components -1, 0 and 1, the staggered momentum
  $`\sum_y (-1)^{y+t} j_y`$ is conserved exactly by the bulk when no force acts (the collision keeps the momentum of
  each node, the streaming moves a population by one node in one step), while a force density $`F_y`$ changes it by
  $`\sum_y (-1)^{y+t} F_y`$ per step, zero for a uniform body force with an even number of nodes along $`y`$. In a
  periodic box with an even number of nodes it therefore stays zero without coupled particles, whose reactions
  excite it, as open faces can, and bounce-back walls keep it; with an odd number of nodes the alternating sign does
  not fit the period, and it is not conserved. It is the lattice Boltzmann form of the pressure oscillations of
  collocated grids that staggered finite-difference grids avoid ([20], chapter 7). The `Density` faces damp it (below).
- **Density faces as inlets.** A `Density` face through which the fluid enters is less robust than a `Velocity`
  inlet: in a channel between bounce-back walls driven by two `Density` faces (a difference of density of 1%,
  inflow velocity about 0.03 in lattice units) the flow is steady for $`\tau \ge 0.6`$ and unstable for
  $`\tau \le 0.55`$ (also with a difference of 0.3%), while a `Velocity` inlet with a `Density` outlet is stable
  down to $`\tau = 0.52`$ with an inflow of 0.05. Without the time filter below the `Density` inlet was unstable
  already at $`\tau = 0.6`$. Prefer a `Velocity` inlet and a `Density` outlet at small $`\tau`$.
- **Entrance and exit regions.** Next to the faces the flow enters and leaves: in a duct driven by two
  `Density` faces the density on the face nodes overshoots the densities of the faces (1.0104 for 1.01 and
  0.9996 for 1.0 in a duct of 16 nodes), and the gradient in the middle is that of a length of 14.6 nodes
  rather than of the 17 between the nodes beyond the faces: 15.6 because of where `Density` faces impose their
  density (above), the rest because of the entrance and exit regions. In the middle the flow is that of the
  incompressible duct for that gradient (within 0.9%).
- Nodes on several open faces (edges and corners): the first face that sets the velocity (`Velocity` or
  `DensityVelocity`) in the order XMin, XMax, YMin, YMax, ZMin, ZMax gives the velocity, and the density too if it
  is a `DensityVelocity` face (otherwise the density comes from the mass balance); if all are `Density` faces, the
  first gives the density and the velocity is zero. A face node next to a solid node with regularized walls is a wall node: velocity zero,
  and $`\rho_b`$ from the mass balance of all its rebuilt links, the solid links as on a wall and the links across
  the face as on a `Velocity` face at rest. With bounce-back walls the bounce-back returns the
  populations from the solid nodes, and the face rebuilds those from beyond the face. Links that cross an
  open face are never bounced back. Malaspinas [22] treats edges and corners with finite differences
  instead; the rule here keeps the scheme local.
- With two `Density` faces at the same density and no walls (the other axes periodic) the mean flow across
  the faces has no restoring force: equal pressures, no friction. Any disturbance moves the whole fluid: with fluid
  fluctuations (which `Density` faces no longer accept, section 7) the mean flow wandered like a free Brownian
  particle until the Mach number check stopped the run (`docs/validation.md`). Walls along the flow damp it by
  viscous friction; a `Velocity` face fixes it.
- With open faces the fluid exchanges momentum with the outside, so its momentum cannot be removed:
  `setFluidMomentumRemovalFrequency(0)` is required. The reaction of a coupled particle acts on the face nodes
  as on any fluid node. The particles themselves still live in OpenMM's periodic box: a particle that crosses
  an open face reappears on the opposite one, so keep them away from the open faces, for example with a repulsive
  wall potential of OpenMM (`docs/user_guide/api_reference.md`, A wall potential for the particles).
- The body acceleration (`setBodyAcceleration()`) acts on the face nodes as on the others, and the velocity of a
  face is the velocity of the fluid $`(\mathbf j + \mathbf F/2)/\rho`$.
- The local regularized boundary condition of Latt [20] (all 19 populations of the face node rebuilt, with the
  velocity or the density imposed on the face node itself) was tried for the faces too, and left out with the one
  of the walls.
- Validation (`docs/validation.md`): a Couette flow between a face at rest and a moving face is linear to
  1e-14, with `Velocity` and with `DensityVelocity` faces; a uniform flow from a `Velocity` or `DensityVelocity` inlet
  to a `Density` or `DensityVelocity` outlet is steady to rounding; a duct driven by a difference of density of 1%
  agrees in the middle with the incompressible solution within 0.9%.

**Time filter of the `Density` faces.** On a node of a `Density` face the velocity across the face, $`v_n`$, used for
the rebuilt populations is

```math
v_n = \tfrac12\,(v_{\mathrm{ZH}} + v_x),
```

the mean of $`v_{\mathrm{ZH}}`$, the velocity that gives the node the density of the face from the populations that
have arrived (the unknown ones replaced by the bounce-back of their opposite directions:
$`\rho_{\mathrm{face}} = \rho_0 + 2\rho_{\mathrm{out}} + \rho_{\mathrm{face}}\, v_{\mathrm{ZH}}`$, with $`v_{\mathrm{ZH}}`$ the component of
the velocity that points into the box, $`\rho_0`$ the sum of the populations along the face and
$`\rho_{\mathrm{out}}`$ that of those that leave through it; Zou and He [23], note 5.1 of Latt [20]), and of
$`v_x`$, the velocity of the node at the start of the step, from its moments and the body force (above). $`v_x`$ is
the outcome of the previous step, in part through the populations rebuilt with $`v_n`$, so the filter acts like a
first-order recursive low-pass filter, roughly an exponential moving average with weight 1/2, on the velocity of the
face:
- in a steady state without body force $`\rho_{\mathrm{face}}\,\rho\,(v_{\mathrm{ZH}} - v_x) =
  (\rho_{\mathrm{face}} - \rho)(\rho - j_n)`$, with $`\rho`$ and $`j_n`$ the density of the face node and its
  momentum into the box, so $`v_{\mathrm{ZH}} = v_x`$ only where the face node has the density of the face, as in a
  uniform flow. Elsewhere the filter changes the steady flow too: in a duct of $`16 \times 4`$ fluid nodes between
  bounce-back walls, driven by two `Density` faces at 1.01 and 1 ($`\tau = 0.8`$), $`v_{\mathrm{ZH}}`$ and $`v_x`$
  differ by 7% on the inlet nodes, and the steady flow differs from the one with $`v_n = v_x`$ by 5% of the largest
  velocity;
- at the frequency of the staggered mode, a period of two steps, the mode is reduced at every return to the
  face instead of being sent back unchanged, so it decays (to 1e-16 in the tests);
- it is local, needs no extra memory, and a restart from `setFluidState()` or a checkpoint is exact, since $`v_x`$
  is contained in the populations. Without the filter ($`v_n = v_x`$, the velocity of the node) the staggered mode
  decays slowly, and the `Density` inlets above become unstable already at $`\tau = 0.6`$. The `Velocity` faces need
  no filter, since they impose $`v_n`$.

## 2. Particle-fluid coupling (implemented on all platforms)

**Euler-Maruyama scheme with the explicit drag** (the default; the frictional coupling of Ahlrichs and Dünweg [5],
reviewed in [6], here at the nearest node, while they interpolate over the eight nodes of the cell, section 9, and by
default without fluctuations of the fluid, section 7). Each coupled particle $`k`$ of mass $`m_k`$ feels

```math
\mathbf F_k = -\gamma m_k\,\bigl(\mathbf v_k - \mathbf u(\mathbf x_k)\bigr) + \mathbf R_k,\qquad
\langle R_k R_k\rangle = 2\gamma m_k k_BT/\Delta t \quad\text{(per component)}.
```

- $`\mathbf u(\mathbf x_k) = \mathbf j/\rho`$ at the nearest lattice node (section 3, Nearest node).
- The fluid at that node receives $`-\mathbf F_k`$. The reactions of the particles at the same node are summed in
  particle order and added to the body force $`\rho\mathbf g`$ of the node.
- In lattice units (time step 1):
  $`\mathbf F = -\gamma m\,(\mathbf v - \mathbf u) + \sqrt{2\gamma m k_BT}\,\boldsymbol\xi`$, with
  $`\boldsymbol\xi`$ three independent $`N(0, 1)`$ numbers.
- Drag and noise are part of the force, so the System is integrated with `VerletIntegrator`.
- This is the explicit scheme. The plugin also offers a time-centred drag (Drag schemes, below).

**Coupling schemes** (`setCouplingScheme()`).
- `EulerMaruyama`, the default: friction and random force as above.
- `NVE`: friction only, with no random force whatever the temperature. Without fluid fluctuations it is the same
  scheme at zero temperature; with them the fluid still fluctuates at the temperature of the force, and the particles
  are thermalized only through the fluid (`setFluidFluctuations()`, section 7).
- With either scheme the coupling neither creates nor removes momentum. When the removal of the fluid momentum is
  switched off (`setFluidMomentumRemovalFrequency(0)`; by default it is removed at every step, Momentum removal
  below), the momentum of particles and fluid changes only by the impulses exchanged with the walls and with the
  outside, as in the balance of section 1 (Solid nodes and walls), and it is constant without walls, body force,
  external forces on the particles and open faces. The total kinetic energy, sum of
  $`\rho u^2\Delta x^3/2`$ over the fluid nodes and $`m v^2/2`$ over the particles, is not conserved. The drag
  dissipates about $`\gamma m\,\lvert\mathbf v - \mathbf u\rvert^2\,\Delta t`$ per step. The viscosity damps the
  motion of the fluid, and in an isothermal lattice Boltzmann model the energy damped by viscosity leaves the model
  instead of heating the fluid.
- Example: with the removal off, without walls and at zero temperature, a particle of mass $`m`$ kicked with
  velocity $`v_0`$ in a fluid at rest of mass $`M`$ ends up moving with the fluid at $`m v_0/(m + M)`$, as in a
  perfectly inelastic collision. The momentum is conserved, and the kinetic energy falls by the factor
  $`m/(m + M)`$.

**Kinetic energy budget (approximate).** With the NVE scheme the kinetic energy plus the energy dissipated by
viscosity and drag stays constant, but only in the hydrodynamic limit, to $`O(\mathrm{Ma}^2, \mathrm{Kn}^2)`$. It is
a check of the model, not an exact conservation law like that of the momentum. In lattice units
($`\Delta x = \Delta t = 1`$, mass in cells $`m_c`$):
- the kinetic energy is $`E = \sum_{\mathrm{nodes}} \rho u^2/2`$, with $`\mathbf u = \mathbf j/\rho`$, plus
  $`\sum_{\mathrm{particles}} m v^2/2`$;
- the viscous dissipation in one step is
  $`\sum_{\mathrm{nodes}} \frac{\tau - 1/2}{2\tau^2\rho c_s^2}\, \Pi^{\mathrm{neq}}:\Pi^{\mathrm{neq}}`$. It follows
  from the Chapman-Enskog relation $`\Pi^{\mathrm{neq}} = -2\rho c_s^2\tau S`$ and the dissipation
  $`2\rho\nu\, S:S`$ with $`\nu = c_s^2\,(\tau - 1/2)`$, and is computed from $`\Pi^{\mathrm{neq}}`$ of the state
  without finite differences;
- the drag dissipation in one step follows from the discrete update: the particle loses
  $`-\mathbf F\cdot(\mathbf v_n + \mathbf v_{n+1})/2`$ and the fluid, with Guo's forcing, receives $`-\mathbf F`$ at
  the velocity $`\mathbf u - \mathbf F/(2\rho)`$ of the node, so the energy dissipated is
  $`-\mathbf F\cdot\left[(\mathbf v_n + \mathbf v_{n+1})/2 - \mathbf u + \mathbf F/(2\rho)\right]`$, with
  $`\mathbf F = m\,(\mathbf v_{n+1} - \mathbf v_n)/\Delta t`$ the coupling force on a particle without other forces,
  as in the test, which holds for both drags.

Measured on the Reference platform (`python/tests/TestEnergyBudget.py`, $`\tau = 1.1`$):
- a shear wave without particles closes to -3.1% of the initial energy with 16 nodes per wavelength and to -0.77%
  with 32: the residual falls as $`k^2`$, as an $`O(\mathrm{Kn}^2)`$ error should;
- a particle kicked in the fluid closes to -4.4% with the explicit drag, the same at Mach numbers 0.035 and 0.10 and
  with $`12^3`$ to $`24^3`$ nodes (-5.5% at $`\tau = 0.62`$). The reaction of the drag acts on a single node, far
  from the
  hydrodynamic limit ($`\mathrm{Kn}`$ of order 1): part of the energy goes into non-hydrodynamic moments, which the
  regularized collision removes and the hydrodynamic formula does not count.

With the Euler-Maruyama scheme the budget gains the work of the random force; in a steady state its mean
power balances the dissipation of the drag and of the viscosity: the fluid, driven by the reactions of the particles,
dissipates by viscosity the energy it receives.

**Order in the lattice step.** Moments, removal of the fluid momentum, coupling, collision and
streaming, the bounce-back at the fluid nodes next to the solid nodes (with the `BounceBack` wall scheme), then
the rebuild of the boundary nodes of regularized walls and open faces (section 1). The coupling therefore sees the fluid
momentum after the removal.

**Time levels.** OpenMM's Verlet integrator is a leapfrog: during the force evaluation of step $`t`$ the velocities
are $`\mathbf v(t - \Delta t/2)`$, half a step behind with respect to all the forces on the particle. The fluid
momentum before the step is, with Guo's forcing, $`\mathbf j = \rho\mathbf u(t) - \mathbf G(t)/2`$, with
$`\mathbf G`$ the total force on the node (the body force minus the coupling forces of its particles), and the
collision gives $`\mathbf j + \mathbf G`$. The explicit drag therefore takes the particle half a step back with
respect to all its forces, and the fluid half a step back with respect to the force on its node only: the viscous
and pressure forces, which act through the streaming, are not split. In a steady state
$`\mathbf v(t - \Delta t/2) = \mathbf v(t)`$, while $`\mathbf j/\rho`$ differs from the velocity of the node by
$`-\mathbf G/(2\rho)`$: this is the term $`\Delta t/(2m_c)`$ by which the self-mobility of the explicit drag is lower
than that of the centred drag (Self-mobility and relaxation time, below).

**When the coupling forces are computed.** The fluid advances once per integration step, in the force
evaluation of the step, which also computes the coupling forces of that step and their reaction on the
fluid. The force evaluations between steps (`getState(getForces=True)`, `getState(getEnergy=True)`)
return the coupling force of the next step, computed on the current fluid, positions and velocities,
without changing the fluid.
- This is OpenMM's convention for every force. `VerletIntegrator` computes the forces at the current positions
  $`\mathbf x(t)`$ and uses them for the next update
  $`\mathbf v(t + \Delta t/2) = \mathbf v(t - \Delta t/2) + \Delta t\,\mathbf F(t)/m`$, and the force in a State at
  time $`t`$ is that $`\mathbf F(t)`$.
- OpenMM relies on it for the kinetic energy of a State: for `VerletIntegrator` it shifts the velocities by half a
  step with the forces of the State, $`\mathbf v(t - \Delta t/2) + \Delta t\,\mathbf F(t)/(2m)`$, which is the
  full-step velocity $`\bigl(\mathbf v(t - \Delta t/2) + \mathbf v(t + \Delta t/2)\bigr)/2`$ only if
  $`\mathbf F(t)`$ is the force of the next step.
- The random numbers of a step are drawn once, by the first evaluation that needs them, and the step
  uses the same ones. The step recomputes the drag with the velocities it finds, so a change of the
  velocities between the evaluations and the step (the reflection at the walls, `setVelocities()`) is
  taken into account. Extra evaluations therefore do not change the trajectory, which is identical with
  and without them, on the GPU platforms as long as no other component of the System draws from OpenMM's generator
  (an `AndersenThermostat`, for example, which draws at the start of the step: an extra evaluation between two steps
  would then take the numbers before it, and the trajectory changes, with the same statistics).
- The CUDA, OpenCL and HIP platforms repeat all the force evaluations of a step when the neighbour list of
  a nonbonded force with a cutoff has to grow (`ContextImpl::calcForcesAndEnergy()`, `finishComputation()`
  returns valid = false). This needs more than about 1250 atoms: OpenMM first allocates 20 tiles of 32 × 32
  atoms per block of 32 atoms, which covers every tile of a smaller System. The repeated
  evaluation comes before the integrator increments the step count, and it applies the coupling forces of
  the step again. Before version 0.2.0 it applied those of the next step, computed on the fluid that had
  already received the reaction of the step, so in that step particles and fluid received different momenta
  (`testRepeatedForceEvaluation`). With the centred drag the evaluation that will be repeated does nothing
  (Solution of the centred drag, below).
- Before the first step of the Context the coupling forces are zero, so that an energy minimization
  before the dynamics sees only the forces of the other terms.
- The coupling is dissipative and has no energy.

**Random force.** On the Reference platform the random numbers come from a generator owned by the
force (SFMT, Box-Muller transform).
- It is seeded with `setRandomNumberSeed()`, or with a unique seed when the seed is 0.
- Its sequence does not depend on the other forces of the System, and the same seed reproduces a
  simulation.
- Its state is not part of OpenMM checkpoints; `LBMForce::createCheckpoint()` saves it.

On the CUDA, OpenCL and HIP platforms the random numbers come from OpenMM's generator
(`IntegrationUtilities`, Gaussian numbers in single precision), seeded with `setRandomNumberSeed()`. OpenMM keeps
one generator per Context: another component that uses it with a different seed (an `AndersenThermostat`, for
example) makes OpenMM stop with an error, and the two seeds must then be set equal. At every step the plugin
reserves one Gaussian float4 per (padded) atom of the System and uses element $`i`$, components $`x`$, $`y`$, $`z`$,
for coupled particle $`i`$. OpenCL generates the same sequence as CUDA with slightly different rounding. The random forces of the GPU platforms and of the Reference platform are
different sequences with the same statistics; at $`T = 0`$ (or with the NVE scheme without fluid fluctuations) the
platforms agree to rounding.

**Walls.** A coupled particle whose nearest node is solid has entered a wall.
- At the start of the step (`updateContextState()`, where OpenMM's `AndersenThermostat` also changes velocities)
  every component of its velocity is reversed if the particle moves into the wall:
  $`\mathbf v\cdot\mathbf n > 0`$.
- $`\mathbf n`$ is the gradient of the solid indicator (1 at solid nodes, 0 at fluid nodes), interpolated
  trilinearly between the eight nodes of the lattice cell that contains the particle. It points from the
  fluid into the wall. For a wall one node thick, the cell of the particle tells from which side it came.
- A particle at a solid node that already moves out of the wall keeps its velocity, so it is not sent
  back into the wall by a second reversal.
- In the step the particle feels the drag of the wall at rest ($`\mathbf u = 0`$) and the random force.
- The reaction on the solid node leaves the fluid, since solid nodes do not collide.
- Uncoupled particles do not see the walls.

**Stability of the explicit drag.** In one step the drag multiplies the velocity of a particle relative to the fluid
by $`1 - \gamma\Delta t`$. In a fluid that does not respond the relative velocity changes sign at every step for
$`\gamma\Delta t > 1`$ and grows without bound for $`\gamma\Delta t > 2`$. At $`\gamma\Delta t = 2`$ the
deterministic motion keeps its amplitude, while the random force makes its variance grow without bound. The fluid of
the node responds within the step too, so heavy particles, or several particles at a node, become unstable at a
smaller $`\gamma\Delta t`$.
- **Linear stability.** Linearize the lattice around a fluid at rest and keep the particles at fixed positions, with
  periodic boundaries and bounce-back walls, in lattice units with masses in units of $`m_c`$. Consider the norm
  $`\sum_{\mathrm{nodes}} c_s^2\sum_i f_i^2/w_i + \sum_k m_k v_k^2`$, in which the momentum of a node and the
  particles count as in the kinetic energy.
  - The regularized collision does not increase it for $`\tau \ge 1/2`$: it keeps the projections of the populations
    on the Hermite polynomials of order 0 and 1, multiplies that on the polynomials of order 2 by $`1 - 1/\tau`$ and
    removes the rest, and these projections are orthogonal for the scalar product weighted by $`1/w_i`$.
  - The streaming with periodic boundaries and the bounce-back move populations between directions of equal weight,
    so they keep it.
  - The explicit drag, with the weight $`\xi_{kj}`$ of node $`j`$ in the stencil of particle $`k`$, multiplies the
    modes of the particles relative to the fluid by $`1 - \gamma\Delta t\,(1 + \lambda)`$ and leaves the others
    unchanged, $`\lambda`$ being the eigenvalues of
    $`\displaystyle B_{kl} = \frac{\sqrt{m_k m_l}}{m_c}\sum_j \xi_{kj}\,\xi_{lj}`$, which couples the particles whose
    stencils share nodes.
  - The linearized step is therefore stable for $`\gamma\Delta t\,\bigl(1 + \lambda_{\max}(B)\bigr) < 2`$, a
    sufficient condition that holds for the whole set of coupled particles. With the nearest node $`B`$ splits into
    the particles of each node and $`\lambda_{\max} = M/m_c`$, with $`M`$ the largest total mass at a node: this is
    the limit $`2/(1 + M/m_c)`$ of a closed cell (Which velocity has the right temperature, below).
  - The diagonal of $`B`$ holds $`K_k m_k/m_c`$, with $`K_k = \sum_j \xi_{kj}^2`$ the self weight of particle $`k`$.
    When no two stencils share a node, $`B`$ is diagonal and $`\lambda_{\max}(B) = \max_k K_k m_k/m_c`$, which does
    not exceed $`K_{\max} m/m_c`$, with $`m`$ the mass of the heaviest particle and $`K_{\max}`$ the largest self
    weight of the stencil: the limit $`2/(1 + K_{\max} m/m_c)`$, used by the warning below, then guarantees
    stability. When particles share a node, or their stencils overlap, $`\lambda_{\max}(B)`$ can be larger and the
    step can be unstable below that limit.
  - The argument does not cover regularized walls, open faces, the nonlinear terms, the forces of the force field and
    the motion of the particles.
- **Thresholds measured** on the Reference platform ($`\tau = 0.62`$, $`\Delta x`$ = 0.5 nm, $`\Delta t`$ = 0.01 ps,
  $`T = 0`$, particles at one node, $`8^3`$ and $`16^3`$ nodes): about 1.4 for one particle of 100 Da (closed cell
  0.86), 0.3 for one of 1000 Da (0.14), 0.6 for three particles of 130 Da (0.32) and 0.5 for four (0.25).
- **Thresholds of the linear model** (`devtools/explicit_drag_stability.py`: spectral radius of the operator of one
  step on $`4^3`$ nodes, $`m_c`$ = 75.3 Da; the hypotheses are listed in the script):
  - in the four cases measured, 1.385, 0.304, 0.636 and 0.515, in agreement with the measurements;
  - for one particle of 1000 Da at the nearest node, where the closed cell gives 0.140: 0.252, 0.271, 0.590, 0.874
    and 0.493 at $`\tau`$ = 0.505, 0.55, 1, 2 and 5; 0.17 to 0.24 next to a bounce-back wall ($`\tau`$ = 0.505 to
    2); 0.140 in a channel one node wide, where the component of the momentum normal to the walls cannot leave the
    node; 0.274 with a second particle of 1000 Da at the neighbouring node;
  - with the trilinear stencil at the centre of a cell ($`K = 1/8`$, limit 0.752): 1.21 at $`\tau`$ = 0.62 and 1.23
    at $`\tau = 1`$.

  In no case does the threshold fall below the limit of the closed cell, which is reached in the channel. These are
  results of the linear model; only the four cases above have been measured.
- **Warnings**, when a Context with coupled particles and the explicit drag is created:
  - $`\gamma\Delta t > 1`$: the relative velocity changes sign at every step;
  - $`\gamma\Delta t \ge 2/(1 + K_{\max} m/m_c)`$, with $`m`$ the mass of the heaviest coupled particle and
    $`K_{\max}`$ the largest self weight of the stencil: 1 for the nearest node and, for a particle at a node, for the
    trilinear and Keys stencils, and 1/8 everywhere for the three-point stencil (section 9). In this range the
    explicit drag may become unstable, and it has not been validated.

  Both recommend the centred drag, which is stable for any friction (Which velocity has the right temperature,
  below). Below the second limit no warning is printed, although particles that share nodes can be unstable there.

**Self-mobility and relaxation time.** The mobility of a dragged particle is $`1/(m\gamma) + y`$, where $`y`$ is the
hydrodynamic self-mobility from the fluid around its node. $`y`$ should depend only on the viscosity
($`y \sim 1/\eta`$), but at the nearest node it contains lattice terms that do not, and the explicit drag lowers it
further by $`\Delta t/(2m_c)`$ (Time levels, above), a term that does not decrease with the viscosity. As a result
$`y\,\eta\,\Delta x`$ of the explicit drag, which should not depend on $`\tau`$, falls with $`\tau`$ and changes sign.
Measured on the Reference platform ($`L`$ = 8 nm, $`\Delta x`$ = 0.5 nm, $`\Delta t`$ =
0.01 ps, $`m`$ = 1000 Da, $`\gamma`$ = 5/ps, protocol of `docs/validation.md`):

| $`\tau`$ | 0.62 | 0.8 | 1.1 | 1.5 | 1.6 | 1.7 | 1.8 | 1.9 | 2.0 | 3.51 |
|---|---|---|---|---|---|---|---|---|---|---|
| $`y\,\eta\,\Delta x`$ | 0.0609 | 0.0577 | 0.0442 | 0.0202 | 0.0134 | 0.0065 | -0.0007 | -0.0080 | -0.0154 | -0.1406 |

(The scan with both drags below gives 0.0443 at $`\tau = 1.1`$, a separate run with the same analysis.) $`y`$
vanishes at $`\tau = 1.79`$ (1.79 also for $`m`$ = 100 Da, $`\gamma`$ = 10/ps). Above it, particles respond less to a
force than Langevin particles with the same friction. A warning is printed when a
Context with coupled particles and the explicit drag has $`\tau > 1.7`$, except with the three-point stencil
(section 9), whose self-mobility stays positive.

With the centred drag (Drag schemes, below) the drag sees the fluid velocity with half of the reaction of the
particle in the same step, $`h\mathbf S/m_c`$, so $`y`$ grows by $`\Delta t/(2m_c)`$, that is by $`(\tau - 1/2)/6`$
in units of $`1/(\eta\,\Delta x)`$. The same protocol, run with both drags, gives exactly that:

| $`\tau`$ | 0.62 | 0.8 | 1.1 | 1.5 | 1.8 | 2.0 | 3.51 |
|---|---|---|---|---|---|---|---|
| $`y\,\eta\,\Delta x`$, explicit | 0.0609 | 0.0577 | 0.0443 | 0.0202 | -0.0007 | -0.0154 | -0.1406 |
| $`y\,\eta\,\Delta x`$, centred | 0.0808 | 0.1077 | 0.1443 | 0.1868 | 0.2160 | 0.2346 | 0.3611 |
| explicit + $`(\tau - 1/2)/6`$ | 0.0809 | 0.1077 | 0.1443 | 0.1868 | 0.2160 | 0.2346 | 0.3611 |

($`m`$ = 1000 Da, $`\gamma`$ = 5/ps; $`m`$ = 100 Da, $`\gamma`$ = 10/ps gives the same values within 0.003.) With the
centred drag $`y`$ is positive at every $`\tau`$, but $`y\,\eta\,\Delta x`$ grows with $`\tau`$: neither drag gives a
self-mobility independent of $`\tau`$.

With the centred drag the particle sees, in the steady state, the velocity of its node, so $`y`$ is the velocity of
the node per unit point force: a steady solution of the lattice Boltzmann equation, a property of the fluid solver
alone. A Fourier calculation of the linearized collision (unit force at one node of a periodic lattice of $`16^3`$
nodes, the mean force removed) gives $`y\,\eta\,\Delta x`$ = 0.0815, 0.1443 and 0.3591 at $`\tau`$ = 0.62, 1.1 and
3.51, close to the values measured with the particle, without any particle or friction. For a two-relaxation-time
collision, in which all the even non-conserved moments relax with $`\tau^+ = \tau`$ and all the odd ones with
$`\tau^-`$, such solutions depend on $`\tau`$ only through the viscosity and
$`\Lambda = (\tau^+ - 1/2)(\tau^- - 1/2)`$ [8]: in the same calculation, with $`\tau^-`$ chosen to keep $`\Lambda`$
fixed, $`y\,\eta\,\Delta x`$ is the same at every $`\tau`$ (0.1215 for $`\Lambda = 3/16`$, 0.1328 for
$`\Lambda = 1/4`$). The regularized collision is not of that kind: it removes the even and the odd non-hydrodynamic
moments at every step, and relaxing only the odd ones with a rate that keeps $`\Lambda`$ fixed still leaves
$`y\,\eta\,\Delta x`$ dependent on $`\tau`$ (0.106 to 0.152 between $`\tau`$ = 0.62 and 3.51, for
$`\Lambda = 3/16`$). A self-mobility independent of $`\tau`$ is therefore obtained with a two-relaxation-time collision
in place of the regularized one, which would also need a fluctuating model other than the one of section 7, since
that one filters those moments. It is not implemented, and the measurement with the plugin itself (a constant force
on a node, without a particle) is still to be done. Without
fluid fluctuations $`y`$ does not enter the diffusion coefficient, which is $`k_BT/(m\gamma)`$, but only the response
to forces and the temperature of the particles; with them the Einstein relation holds with this same $`y`$
(`docs/validation.md`), and the diffusion coefficient keeps its dependence on $`\tau`$.

**Kinetic temperature.** OpenMM's leapfrog stores the velocities at half steps. This paragraph is about
the explicit drag; for the centred drag see Which velocity has the right temperature, below.
- For a free particle with fluid at rest, the temperature measured from half-step velocities is
  $`T/(1 - \gamma\Delta t/2)`$. Measured from full-step velocities
  $`\mathbf v(t) = \bigl(\mathbf v(t - \Delta t/2) + \mathbf v(t + \Delta t/2)\bigr)/2`$, it is $`T`$.
- The fluid has no thermal fluctuations of its own and takes part of the momentum of the particles, so the particles
  are slightly colder than $`T`$. Measured on the Reference platform with 200 free beads of 100 Da, $`\Delta x`$ =
  0.5 nm, $`\Delta t`$ = 0.01 ps, $`\tau = 1.10`$, $`\gamma\Delta t = 0.1`$ and $`T`$ = 300 K: 295.8 ± 0.4 K from
  full-step velocities and 311.7 ± 0.4 K from half-step velocities, where $`T/(1 - \gamma\Delta t/2)`$ = 315.8 K.
- **The temperature reported by OpenMM is the full-step one.** The kinetic energy of a State, used by
  `StateDataReporter`, is computed by OpenMM from $`\mathbf v(t - \Delta t/2) + \Delta t\,\mathbf F(t)/(2m)`$ with
  the coupling force of the next step (see above), which is the full-step velocity: it equals the temperature from
  full-step velocities to rounding (checked by `testFullStepKineticEnergy` on every platform and with both drags;
  measured once: 293.98 K both, within 4e-12 K, on 200 samples of 200 beads at 300 K on the Reference platform,
  `docs/validation.md`). With the explicit drag this is the right temperature; with the centred drag it is lower
  than the half-step one. Before version 0.1.0 of this plugin the forces between steps were those of the last step,
  and this temperature was wrong for coupled particles: for a free particle
  $`T\,\bigl[(1 - 3a/2)^2/(1 - a/2) + 9a/2\bigr]`$ with $`a = \gamma\Delta t`$, 363 K at 300 K and $`a = 0.1`$.

**Drag schemes** (`setDragScheme()`, fixed when the Context is created). Two time discretizations of the
drag, with the same random force (same variance, numbers drawn in the same order).
- `Explicit`, the default: the scheme above,
  $`\mathbf F_k = -\gamma m_k\,\bigl(\mathbf v_k(t - \Delta t/2) - \mathbf j_c/\rho_c\bigr) + \mathbf R_k`$, with
  $`\mathbf j_c`$ the momentum of the node before the step (Time levels, above).
  Among the discrete Langevin integrators it is the scheme of Groot and Warren [12] with $`\lambda = 1/2`$: velocity
  of the particle half a step before the force, new random numbers at every step.
- `Centered`: the velocities of particle and fluid at the time $`t`$ of the force,

  $`\displaystyle \mathbf F_k = -\gamma m_k\,\bigl(\mathbf v_k(t) - \mathbf u_c(t)\bigr) + \mathbf R_k,`$

  with $`\mathbf v_k(t) = \mathbf v_k(t - \Delta t/2) + \Delta t\,(\mathbf F^{\mathrm c}_k + \mathbf F_k)/(2m_k)`$,
  where $`\mathbf F^{\mathrm c}_k`$ is the sum of the other forces on the particle, and
  $`\mathbf u_c(t) = (\mathbf j_c + \mathbf G_c/2)/\rho_c`$, the velocity that the collision puts in the equilibrium
  of the node $`c`$ (Guo forcing, section 1), $`\mathbf G_c`$ being the total force on the node, body force minus
  the forces of its particles. For a particle in a fluid at rest it is the scheme of Brünger, Brooks and Karplus
  [13] (midpoint drag, new random numbers at every step).

**Solution of the centred drag.** The system is implicit but linear, and couples only the particles of the same
node. In lattice units ($`\Delta t = 1`$, $`h = 1/2`$, $`a = \gamma h`$, masses in cell masses), with
$`\tilde{\mathbf v}_k = \mathbf v_k(t - h) + h\,\mathbf F^{\mathrm c}_k/m_k`$,
$`\tilde{\mathbf u} = (\mathbf j_c + h\rho_c\mathbf g)/\rho_c`$, $`m_c = \rho_c`$, and $`M`$, $`\tilde{\mathbf P}`$
and $`\mathbf R`$ the sums over the particles of the node of $`m_k`$, $`m_k\tilde{\mathbf v}_k`$ and
$`\mathbf R_k`$:

```math
\begin{aligned}
\mathbf S &= \frac{-\gamma\,(\tilde{\mathbf P} - M\tilde{\mathbf u}) + \mathbf R}{1 + a + aM/m_c},\qquad
\mathbf u_c(t) = \tilde{\mathbf u} - h\,\mathbf S/m_c,\\
\mathbf F_k &= \frac{-\gamma m_k\,\bigl(\tilde{\mathbf v}_k - \mathbf u_c(t)\bigr) + \mathbf R_k}{1 + a}.
\end{aligned}
```

$`\mathbf S`$ is the sum of the forces $`\mathbf F_k`$ and the node receives $`-\mathbf S`$, so the momentum that the
particles gain is the one that the node loses, random force included. A solid node is a wall at rest of infinite
mass: $`\mathbf u_c(t) = 0`$, the term $`aM/m_c`$ drops out, and $`-\mathbf S`$ is transferred to the wall
(`getWallForce()`, section 1). The particles of a node are summed in particle order, as
for the reaction of the explicit drag. The force $`\mathbf F^{\mathrm c}_k`$ is read from OpenMM's forces after the
other forces of the System have been computed, so:
- `LBMForce` must be the last force of the System (checked when the Context is created). On the Reference
  platform the forces are summed in the order of the System.
- The System must not contain virtual sites: OpenMM moves their forces to the particles that define them
  only after all the forces have been computed.
- When `getState()` asks for the forces of a subset of the force groups, the coupling force returned between
  steps is computed with the forces of those groups only.
- Constraints are applied by the integrator after the forces, and the drag does not see them.

On the Reference platform `execute()` finds the other forces already summed in OpenMM's force array, since
`LBMForce` is the last force. On the CUDA, OpenCL and HIP platforms the forces of the System are complete only
at the end of the force evaluation, so the centred drag runs in a `ForcePostComputation`, which OpenMM calls
after all the forces (`finishComputation()`, OpenMM 8.3 to 8.6) and, since `LBMForce` is the last force, after
the post-computations of the other forces, such as the one that joins the separate PME stream of the CUDA
platform (`test_centered_drag_sees_all_forces`).
- $`\mathbf F^{\mathrm c}`$ is read from OpenMM's fixed point force buffer. The OpenCL platform also has floating
  point force buffers, which it adds to the fixed point one only after the post-computations: they are read too. On
  one device OpenMM's own forces do not write them during the evaluation (OpenMM 8.3 to 8.6), but forces of other
  plugins may.
- When the neighbour list of a nonbonded force has overflowed, OpenMM has already marked the evaluation as
  invalid when the post-computation runs, and will repeat it: the other forces are then incomplete, and the
  post-computation does nothing. The lattice step is done in the repeated evaluation, with the complete
  forces (`testCenteredRepeatedEvaluation`).
- The arithmetic is that of the Reference platform: one thread per particle computes $`\tilde{\mathbf v}_k`$, its
  random force and its key $`\mathrm{node}\cdot N_p + i`$; the keys are sorted with OpenMM's `ComputeSort`, in every
  force evaluation; the first key of each node solves the node and writes the forces of its particles and, in a
  lattice step, the reaction $`-\mathbf S`$ (to the walls at a solid node).

**Which velocity has the right temperature.** Consider the particles of a node and their cell alone, without other
forces, streaming and viscosity (a closed system with a fluctuation-dissipation balance). Its dissipative modes have
the rates $`\lambda = \gamma`$ (relative motion of the particles) and $`\gamma\,(1 + M/m_c)`$ (particles against the
cell); let $`z = \lambda\Delta t/2`$.
- With the centred drag the velocities at the half steps, those of the State, are canonical for every
  $`\gamma\Delta t`$ and number of particles, and the update is stable for every $`\gamma\Delta t`$ (amplification
  factor $`(1 - z)/(1 + z)`$; for $`z > 1`$ the relaxation alternates in sign, which is stable but not accurate).
  The full-step velocities have the temperature $`T/(1 + z)`$ per mode: for one particle, between
  $`T/(1 + \gamma\Delta t/2)`$ when the cell is heavy and $`T/\bigl(1 + \gamma\Delta t\,(1 + m/m_c)/2\bigr)`$ when
  the cell keeps the momentum.
- With the explicit drag the full-step velocities are canonical and the half-step ones have $`T/(1 - z)`$; the
  closed system is stable only for $`\gamma\Delta t\,(1 + M/m_c)/2 < 1`$. In the lattice the streaming carries the
  momentum of the node away. Linearized, with periodic boundaries and bounce-back walls, this limit with $`M`$ the
  largest total mass at a node is a sufficient condition of stability for the nearest node, and the thresholds
  measured and those of the linear model lie between it and the limit $`\gamma\Delta t < 2`$ of a single particle in
  a fluid that does not respond (Stability of the explicit drag, above).
- For a harmonic force (frequency $`w`$) both have a configurational error of order $`(w\Delta t)^2`$:
  $`\langle x^2\rangle`$ is $`1/\bigl(1 - (w\Delta t)^2/4\bigr)`$ times the exact value for the centred drag,
  $`1/\bigl(1 - (w\Delta t)^2/(2\,(2 - \gamma\Delta t))\bigr)`$ for the explicit one with the fluid at rest (a
  heavy cell; with a cell that moves the factor of the explicit drag changes, that of the centred drag does not). In
  coarse-grained models $`w\Delta t \lesssim 0.1`$, so the error is below 0.3% (for the explicit drag when
  $`\gamma\Delta t \lesssim 1/3`$). Schemes with exact configurations exist (the family
  analysed in [14, 15]), but none of them has an on-site velocity with the exact temperature [14].

`StateDataReporter` reports the temperature of the full-step velocity (section 2, Kinetic temperature):
right with the explicit drag, lower with the centred drag. The plugin chooses the velocity automatically:
`openmmlbm.LBMTemperatureReporter` reads the drag scheme of the force and reports the temperature of the coupled
particles from the full-step velocities with the explicit drag and from the half-step velocities with the centred
drag, the velocities that are canonical for each drag in the local model above. In the lattice the particles are
colder than $`T`$ with both drags without fluid fluctuations (below), and with them the explicit drag makes them too
hot (section 7). The examples take the temperature from it.

**Temperature with a fluid without fluctuations.** The fluid has no thermal fluctuations of its own, so the coupled
particles are colder than $`T`$ (Kinetic temperature, above). The centred drag couples a particle to the velocity of
its own cell within the step, the cell responding to the force of the particle (the term $`h\mathbf S/m_c`$), so the
deficit is larger than with the explicit drag. Measured on the Reference platform ($`8^3`$ nodes, $`\Delta x`$ = 0.5
nm, $`\Delta t`$ = 0.01 ps, $`\tau = 0.8`$, $`\gamma\Delta t = 0.1`$, $`T`$ = 300 K, particles of 100 Da, so
$`m/m_c = 1.3`$; 2000 steps after 500, seed 1):

| | 100 particles | 10 particles | 100 particles, fluid 100 times denser |
|---|---|---|---|
| `Explicit`, full-step $`T`$ (K) | 285.8 | 293.0 | 296.8 |
| `Centered`, half-step $`T`$ (K) | 269.6 | 275.9 | 296.7 |

These are single runs of 2000 steps, whose replicas with other seeds scatter by 2 to 4 K: runs of $`10^5`$ steps
give 288 to 290 K with the explicit drag and 271 to 273 K with the centred drag, with 10 and with 100 particles alike.
With a heavy fluid both schemes give $`T`$ to 1%; at the density of water the deficit of the centred drag is about 9%
and does not decrease with fewer particles. It follows from linear response: with
$`\mathbf F = -\zeta\,(\mathbf v - \mathbf u) + \mathbf R`$ and the fluid answering the reaction with
$`\mathbf u = -y_0\mathbf F`$, the force is $`(-\zeta\mathbf v + \mathbf R)/(1 + \zeta y_0)`$, and the kinetic
temperature is $`T/(1 + \zeta y_0)`$. Here $`y_0`$ is the part of the response of the fluid that is instantaneous on
the time scale $`1/\gamma`$, smaller than the steady self-mobility $`y`$ of the paragraph above: with the steady $`y`$
the formula would give 282 K for the explicit drag in this setup, against the 288 to 290 K measured. The centred drag
adds to $`y_0`$ the term $`\Delta t/(2m_c)`$ of the same step (Self-mobility, above), so
$`\zeta\,(y_{0,\mathrm{centred}} - y_{0,\mathrm{explicit}}) = \gamma\Delta t\, m/(2m_c)`$: measured 0.032, 0.063 and
0.127 at $`\gamma\Delta t`$ = 0.05, 0.1 and 0.2 with 10 particles, against 0.033, 0.066 and 0.133. With a fluid that
does not respond ($`10^4`$ times denser) both drags give the exact values of their discretization, at
$`\gamma\Delta t`$ = 0.1, 0.5 and 1.5, within 2e-4, the statistical error (`docs/validation.md`). With a fluid that
has thermal fluctuations of its own the same argument gains a term, and only the centred drag gives the right
temperature (section 7, Particles in the fluctuating fluid).

The extra deficit of the centred drag grows with $`\gamma\Delta t\, m/m_c`$, so it is large for heavy particles or large
friction, while the diffusion coefficient does not change. Measured on CUDA (mixed precision; stochastic
tests T2, T6, T7 and examples, `docs/validation.md`), with the temperature that is right for each drag:

| System | $`m/m_c`$ | $`\gamma\Delta t`$ | `Explicit`, full step | `Centered`, half step | centred predicted from the explicit value |
|---|---|---|---|---|---|
| 64 free particles of 1000 Da (T6), 300 K | 13.3 | 0.05 | 270.4 K | 207.7 K | 208 K |
| same, $`\gamma`$ = 10/ps | 13.3 | 0.1 | 254.0 K | 161.1 K | 163 K |
| SOD1, COCOMO2 (110 beads), 298 K, three runs of 200 ns | 1.32 (mean) | 0.1 | 294.0 K | 277.5 K | 276 K |
| SOD1 with friction 30/ps, 50 ns | 1.32 (mean) | 0.3 | 294.6 K | 250.2 K | 246 K |

The prediction is $`1/T_{\mathrm{centred}} = 1/T_{\mathrm{explicit}} + \gamma\Delta t\, m/(2m_cT)`$, for the protein
with the mean bead mass. In T6 the diffusion coefficient of the particles is the same with both drags
($`D/\bigl(k_BT/(m\gamma)\bigr)`$ = 0.984 and 1.010 at $`\gamma`$ = 5 and 10/ps, for both), and so is the diffusion
of the centre of mass of SOD1 (`docs/validation.md`), and the normalized velocity autocorrelation of the centred
drag is closer to the response to a kick computed with the same drag (fluctuation-dissipation for the dynamics:
ratio 0.97 to 0.79 between 0.05 and 1 ps, against 0.93 to 0.50 with the explicit drag). So, without thermal
fluctuations of the fluid, the centred drag keeps the diffusion and is stable for any friction, but its kinetic
temperature is lower. With the fluctuating fluid of section 7 the centred drag gives $`T`$, as the local
fluctuation-dissipation balance of the centred drag (Which velocity has the right temperature, above) suggests for
particles and cells together, while the explicit drag makes the particles too hot (section 7, Particles in the
fluctuating fluid).

**Per-cell reaction on the GPU platforms.** The reaction forces of the particles in the same cell are
summed without atomic operations (`platforms/common/src/kernels/lbmCoupling.cc`), by sorting keys and
reducing segments with one writer per cell, as in the parallel spreading of the immersed boundary method of
Kassen et al. [16] (their case of a single node per point):

1. one thread per particle computes its force and the key $`\mathrm{node}\cdot N_p + i`$, unique, with $`N_p`$ the
   number of coupled particles and $`i`$ the index of the particle in the list of the force;
2. the keys are sorted with OpenMM's `ComputeSort`, by $`\pi(\mathrm{node})\cdot N_p + i`$ with $`\pi`$ a permutation
   of the nodes (below);
3. the first entry of each node adds the reactions of its particles, in particle order, and writes the sum
   to the node: one writer per node;
4. after the collision the nodes that received a reaction are set back to zero.

With the centred drag, step 1 computes $`\tilde{\mathbf v}_k`$ and the random force $`\mathbf R_k`$, the keys are
sorted in every force evaluation, and in step 3 the first entry solves the node, writes the forces of its particles
and, in a lattice step, the reaction $`-\mathbf S`$. The result is reproducible bit for bit, and the sum is taken in
the order of the Reference platform.

The keys of a node stay contiguous and in particle order whatever the order of the nodes, so the permutation
$`\pi(n) = a\,n \bmod N`$, with $`N`$ the number of nodes stored and $`a`$ the first integer from the one nearest to
$`0.618\,N`$ upwards that is coprime with $`N`$, changes neither the kernels nor the results; it is the sort key of
`ComputeSort` (`CouplingSortTrait` in `platforms/common/src/CommonLBMKernels.cpp`). It spreads the sort keys
uniformly over their
range wherever the particles are, and the sort uses buckets of equal width between the smallest and the largest sort
key. `ComputeSort` sorts a bucket larger than a work group with a single work group in global memory, so the largest
bucket sets the cost of the sort. Sorted by $`\mathrm{node}\cdot N_p + i`$ the keys follow the particles, which crowd
in some regions of the box; and OpenMM's other way of choosing the buckets, from 64 keys taken at fixed intervals of
the array, which is in particle order, failed with the particles of copies of a protein in order: all the samples
came from one layer of copies, and 97% of the keys of $`5.6\cdot10^4`$ particles went into one bucket (7.4 ms of a
step of 8.7 ms on an A100, versions 0.1.0 to 0.4.0).

**Forces on the particles.** The coupling forces (in the evaluation of a step those of the step, between steps those
of the next step: When the coupling forces are computed, above) are added to OpenMM's force buffer, in fixed point
(resolution $`2^{-32}`$ kJ/mol/nm), at every force evaluation; with the centred drag in the post-computation. OpenMM
handles the forces in its "real" type: on the OpenCL platform, in single and mixed precision, the total force on a
particle is rounded to single precision, while the fluid receives the exact reaction, so the total momentum is
conserved there to about 1e-8. With CUDA in mixed or double precision, and with OpenCL in double precision, it is
conserved to 1e-13 (`docs/validation.md`).

**Momentum removal.** When it is enabled, on the steps whose index is a multiple of the removal frequency, the
momentum of the fluid is removed right after the moments are computed and before the coupling. The index of a step
is the step count of the Context when the step starts: 0 for the first step of a new Context, and restored by
checkpoints, so a run restarted from a checkpoint removes the momentum at the same steps as an uninterrupted one.
The default frequency is 1, every step. The plugin sums $`\rho`$ and $`\mathbf j`$ over the lattice, computes
$`\mathbf u_{\mathrm{cm}} = \sum\mathbf j/\sum\rho`$ and applies
$`\mathbf j \leftarrow \mathbf j - \rho\,\mathbf u_{\mathrm{cm}}`$ at every node; $`\Pi^{\mathrm{neq}}`$ is left
unchanged. The populations are then rebuilt from the corrected moments by the collision. The sums use two-stage
reductions without atomic operations. The removal takes momentum out of the fluid, so the momentum balances of this
document (section 1, Solid nodes and walls, and the coupling schemes above) hold with the removal switched off.

**Fluid update.** The fluid is advanced once per time step. `VerletIntegrator::step()` calls
`ContextImpl::updateContextState()` before computing the forces of each step; `LBMForceImpl` uses that
call to mark the next force evaluation as the one that advances the fluid. This is how OpenMM's own
forces with internal state (`CMMotionRemover`, `AndersenThermostat`, `MonteCarloBarostat`) act once
per step. Other force evaluations (`getState(getForces=True)`, for example) do not advance the fluid: they
compute the coupling force of the next step without its reaction on the fluid, with the random numbers of
that step drawn once (When the coupling forces are computed, above).

## 3. Units and conversions (implemented)

The public API uses OpenMM units: nm, ps, Da (g/mol), K and kJ/mol. The inputs are physical quantities: the fluid
is given by its kinematic viscosity and the coupling by its temperature, which every script should set (at 0 K the
model has no noise); the parameters of the method, such as $`\tau`$ and $`k_BT`$ in lattice units, are computed from
them and are not inputs. Internally the plugin works in lattice units only, as is usual for lattice Boltzmann [7]. `LBMForceImpl::computeLatticeParameters()` computes the lattice
parameters of the fluid ($`\tau`$, $`\omega`$, the initial velocity, the body acceleration and the velocities and
densities of the faces) and passes $`\Delta x`$, $`\Delta t`$, $`\rho_0`$, the friction and $`k_BT`$, from which
every kernel converts the quantities of the particles with the same factors:

| Quantity | Lattice unit | OpenMM value |
|---|---|---|
| length | $`\Delta x`$ | box length / number of nodes (cells must be cubic) |
| time | $`\Delta t`$ | integrator step size |
| mass | $`m_c = \rho_0\,\Delta x^3`$ | $`\rho_0`$ = `setFluidDensity()`, in Da/nm³ |
| density | $`\rho_0`$ | the fluid at rest has lattice density 1 |
| velocity | $`\Delta x/\Delta t`$ | $`u_{\mathrm{lattice}} = u\,\Delta t/\Delta x`$ |
| acceleration | $`\Delta x/\Delta t^2`$ | $`g_{\mathrm{lattice}} = g\,\Delta t^2/\Delta x`$ |
| force on a cell | $`m_c\,\Delta x/\Delta t^2`$ | $`F_{\mathrm{lattice}} = F\,\Delta t^2/(m_c\,\Delta x)`$ |
| kinematic viscosity | $`\Delta x^2/\Delta t`$ | $`\tau = 3\nu\,\Delta t/\Delta x^2 + 1/2 > 1/2`$ |
| particle mass | $`m_c`$ | $`m_{\mathrm{lattice}} = m/m_c`$, with $`m`$ from the System |
| friction | $`1/\Delta t`$ | $`\gamma_{\mathrm{lattice}} = \gamma\,\Delta t`$ |
| thermal energy | $`m_c\,\Delta x^2/\Delta t^2`$ | $`(k_BT)_{\mathrm{lattice}} = k_BT\,\Delta t^2/(m_c\,\Delta x^2)`$ |

With these units the drag and the noise keep their form on the lattice (time step 1):

```math
F_{\mathrm{lattice}} = -\gamma_{\mathrm{lattice}}\, m_{\mathrm{lattice}}\,
(v_{\mathrm{lattice}} - u_{\mathrm{lattice}}) +
\sqrt{2\gamma_{\mathrm{lattice}}\, m_{\mathrm{lattice}}\,(k_BT)_{\mathrm{lattice}}}\;\xi.
```

This is the physical force times $`\Delta t^2/(m_c\,\Delta x)`$, as it must be. Forces return to OpenMM multiplied
by $`m_c\,\Delta x/\Delta t^2`$, in Da nm/ps² = kJ/mol/nm.

**Example** (the fluid of the SOD1 runs of `examples/cocomo/diffusion.py`: the density of water and five times its
viscosity at 20 °C):

- $`\rho_0`$ = 602.2 Da/nm³, $`\nu`$ = 5.0175 nm²/ps, box 15 nm with 30 nodes, $`\Delta t`$ = 0.01 ps;
- this gives $`\Delta x`$ = 0.5 nm, $`m_c`$ = 75.275 Da and $`\tau = 1.1021`$;
- the velocity unit is 50 nm/ps (lattice sound speed 28.9 nm/ps) and the force unit is 3.764e5 kJ/mol/nm;
- at $`T`$ = 298 K, $`(k_BT)_{\mathrm{lattice}} = 1.3166\cdot 10^{-5}`$;
- $`\gamma`$ = 10 /ps, the friction of these runs, gives $`\gamma_{\mathrm{lattice}} = 0.1`$.

**The time step is set by the molecular dynamics.** In a stand-alone LB simulation $`\Delta t`$ is a numerical
parameter, chosen to keep the Mach number small [7]. Here the fluid advances once per integrator step, so
$`\Delta t`$ is the step size of OpenMM. Viscosity and resolution are therefore coupled:
$`\tau - 1/2 = 3\nu\,\Delta t/\Delta x^2`$. With $`\Delta t`$ = 0.01 ps:

| $`\Delta x`$ | water at 20 °C, $`\nu`$ = 1.0035 nm²/ps | 5 × water |
|---|---|---|
| 0.5 nm | $`\tau = 0.62`$ | $`\tau = 1.10`$ |
| 0.25 nm | $`\tau = 0.98`$ | $`\tau = 2.91`$ |

Typical velocities are far below the lattice sound speed. The thermal velocity of a 100 Da bead at 298 K along one
axis is 5e-3 times the lattice sound speed, and the fluid it drives moves slower, so the fluid is in the
quasi-incompressible regime for which the model is accurate.

**Nearest node.** Lattice node $`(i, j, k)`$ sits at $`(i\,\Delta x, j\,\Delta x, k\,\Delta x)`$. A particle at
$`x`$ belongs to the node $`i = \mathrm{round}(x/\Delta x) \bmod n`$, after wrapping $`x`$ into the box. Node $`i`$
therefore owns the interval $`[(i - 1/2)\,\Delta x, (i + 1/2)\,\Delta x)`$.

The thermal energy is $`k_BT`$, with $`k_B`$ = `BOLTZ` of OpenMM, in kJ/mol. The body force on the fluid is set as
an acceleration (`setBodyAcceleration()`); the force density on a node is $`\rho\, g_{\mathrm{lattice}}`$.

Changing the integrator step size after creating the Context would change the lattice time step,
so it is rejected.

## 4. Storage and ordering (implemented)

- **Node index.** Node $`(i, j, k)`$ has index $`i + n_x\,(j + n_y k)`$.
- **Populations.** Stored as deviations from the rest equilibrium, $`\delta f_q = f_q - w_q`$, at
  `[q*numNodes + node]`, with the velocity set of `openmmapi/include/internal/D3Q19.h`:

| $`q`$ | $`\mathbf c_q`$ | weight |
|---|---|---|
| 0 | (0, 0, 0) | 1/3 |
| 1, 2 | (1, 0, 0), (-1, 0, 0) | 1/18 |
| 3, 4 | (0, 1, 0), (0, -1, 0) | 1/18 |
| 5, 6 | (0, 0, 1), (0, 0, -1) | 1/18 |
| 7, 8 | (1, 1, 0), (-1, -1, 0) | 1/36 |
| 9, 10 | (1, -1, 0), (-1, 1, 0) | 1/36 |
| 11, 12 | (0, 1, 1), (0, -1, -1) | 1/36 |
| 13, 14 | (0, 1, -1), (0, -1, 1) | 1/36 |
| 15, 16 | (1, 0, 1), (-1, 0, -1) | 1/36 |
| 17, 18 | (-1, 0, 1), (1, 0, -1) | 1/36 |

- **Deviations from the rest equilibrium.** The rest equilibrium at lattice density 1 is $`f_q = w_q`$, so the
  populations are close to the weights, and the hydrodynamic signal is a small difference
  $`\delta f_q = f_q - w_q`$.
  - Storing $`f_q`$ itself would keep that signal only in the last digits of numbers of order 0.05. With a slow flow
    on a large lattice the total momentum then drifts by rounding: 3e-5 of the momentum with $`64^3`$ nodes, 20000
    steps and a fluid velocity of 5e-7 nm/ps, in double precision.
  - Storing $`\delta f_q`$ keeps the full precision of the type for the signal.
  - The moments follow from the sums of the weights: $`\rho = 1 + \sum_q \delta f_q`$,
    $`\mathbf j = \sum_q \mathbf c_q\,\delta f_q`$ ($`\sum_q w_q = 1`$, $`\sum_q w_q\mathbf c_q = 0`$). The
    non-equilibrium part $`\delta f - \delta f^{\mathrm{eq}}`$ is unchanged, with
    $`\delta f^{\mathrm{eq}} = f^{\mathrm{eq}} - w`$ computed directly (`D3Q19::equilibriumDeviation`).
  - Bounce-back copies $`\delta f`$ unchanged, since opposite directions have the same weight. The momentum exchange
    uses the full $`f = \delta f + w`$, whose part $`w`$ carries the static pressure on the walls.
- **Checkpoints.** A plugin cannot add data to OpenMM checkpoints. `LBMForce::createCheckpoint()` writes
  what they miss: the populations, the random numbers already drawn for the next step, the momentum given
  to the walls in the last step and, on the Reference platform, the random number generator of the force
  (on the GPU platforms it is OpenMM's, which the OpenMM checkpoint contains). With both checkpoints a run
  continues bit for bit (`testCheckpointWithRandomForce`). `LBMForceImpl` writes a header before the data
  of the kernel: a tag, the format version (6), the platform, the grid size, the number of coupled particles,
  the drag scheme, whether the fluid fluctuates, the wall scheme, the boundary types of the six faces and the
  interpolation stencil. A checkpoint is refused on another platform, with another grid, number of coupled particles,
  drag scheme, switch of the fluid fluctuations, wall scheme, types of the faces or interpolation stencil, and on the
  GPU platforms with another size of the floating point type of the fluid: single precision against mixed or double
  precision, while mixed and double precision, which both store the fluid in double, are not told apart (load a
  checkpoint with the precision that wrote it). A checkpoint of version 1 (plugin version 0.1.0) is read as one of
  the explicit drag, those of versions 1 and 2 (plugin versions 0.1 and 0.2) as ones without fluid fluctuations,
  those of versions 1 to 3 as ones with bounce-back walls, those of versions 1 to 4 as ones with periodic faces and
  those of versions 1 to 5 as ones with the nearest node. The boundary nodes
  have no state of their own beyond the populations (the time filter of the `Density` faces reads the velocity
  of the previous step from them), so the restart is exact with walls and open faces too
  (`testFluctuationsRestart`, `testFluidStateRestartWithBoundaries`).
- **Fluid state.** `getFluidState()` returns the deviations $`\delta f_q`$ in this layout, in lattice units: a
  population is the value plus $`w_q`$. Saving and restoring them is exact, so a restarted run is identical to an
  uninterrupted one.
- **Initial state.** A new Context starts from the equilibrium at lattice density 1 and the initial
  velocity, at every fluid node.

## 5. Precision (implemented)

The fluid (populations and moments) uses the "mixed" type of the platform:

- float when the platform `Precision` is `single`;
- double when it is `mixed` or `double`.

The Reference platform always uses double precision.

With the deviations $`\delta f_q`$ the resolution of single precision applies to the signal itself rather than to
the populations of order 0.05, which matters most for weak forces and slow flows. `mixed` is still
recommended for production.

## 6. Stability checks (implemented)

The model is accurate only in the quasi-incompressible regime and for relaxation times in a moderate
range. The plugin checks both.

**At Context creation.**
- $`\tau > 1/2`$ holds by construction, since a viscosity that is not positive is an error.
- A warning is printed on stderr if $`\tau`$ is outside [0.505, 2].
- With coupled particles and the explicit drag, warnings for $`\tau > 1.7`$ (not with the three-point stencil),
  $`\gamma\Delta t > 1`$ and $`\gamma\Delta t \ge 2/(1 + K_{\max} m/m_c)`$, the stability limit of the heaviest
  coupled particle alone with its cell (section 2, Stability of the explicit drag),
  and, with fluid fluctuations and the `EulerMaruyama` scheme at $`T > 0`$, a warning that the particles will be too hot, with
  the estimate $`\gamma\Delta t\, m/(2m_c)`$ for the heaviest one (section 7), times the self weight of the
  interpolation stencil averaged over a cell (section 9); with the centred drag, an error if
  `LBMForce` is not the last force or the System has virtual sites (section 2, Solution of the centred drag).
- With fluid fluctuations at $`T > 0`$, a line with $`k_BT`$ in lattice units and the thermal Mach number, and a
  warning if $`k_BT`$ exceeds 1/3000, the largest value validated (section 7, Size of the fluctuations).

**During the simulation.**
- Every $`N`$ steps the plugin computes the largest Mach number of the fluid,
  $`\mathrm{Ma} = \max\lvert\mathbf u\rvert/c_s`$, with $`\mathbf u = \mathbf j/\rho`$ and $`c_s = 1/\sqrt3`$ in
  lattice units.
- $`N`$ is set with `setMachCheckFrequency()`; the default is 100 and 0 disables the check.
- If $`\mathrm{Ma}`$ exceeds the limit set with `setMachNumberLimit()` (default 0.3), the plugin throws an
  `OpenMMException` that reports the step and the value.
- `getFluidMachNumber(context)` returns the current value, for monitoring.
- The check runs after a lattice step that brings the step count of the Context to a multiple of $`N`$ (the
  momentum removal, instead, uses the step count at the start of the step). On the CUDA, OpenCL and HIP
  platforms the maximum is taken by work group on the device and then over the work groups on the host,
  without atomic operations.

**Why 0.3.** It is the usual limit of the incompressible approximation: density fluctuations scale as
$`\mathrm{Ma}^2`$, about 9% at $`\mathrm{Ma} = 0.3`$. In addition, the second-order equilibrium of D3Q19 lacks the
$`u^3`$ terms, so the viscous stress has an error of order $`\mathrm{Ma}^3`$, and the stability margin shrinks
quickly as $`\tau`$ approaches 1/2. Beyond 0.3 the state is no longer physical, so the simulation is stopped. In the
target applications without fluid fluctuations the velocities are between 1e-3 and 1e-2 times the sound speed: the
thermal velocity of a 100 Da particle at 298 K along one axis is 5e-3 times the sound speed with $`\Delta x`$ = 0.5 nm
and $`\Delta t`$ = 0.01 ps. With fluid fluctuations the check, which takes the largest $`\lvert\mathbf j/\rho\rvert`$
over the nodes, also sees the thermal velocities of the nodes: the largest is about 5 $`\mathrm{Ma}_{\mathrm{th}}`$
(section 7), 0.03 for water at 300 K with $`\Delta x`$ = 0.5 nm and $`\Delta t`$ = 0.01 ps and 0.17 at
$`k_BT = 1/3000`$, below 0.3 but above the 0.1 of the warning of debug builds (below) from $`k_BT \approx 10^{-4}`$.

**Debug builds** (CMake option `-DLBM_DEBUG=ON`, which defines the macro `LBM_DEBUG`):
- a warning is printed on stderr the first time $`\mathrm{Ma}`$ exceeds 0.1, where the accuracy starts to degrade;
- the lattice parameters are printed when a Context is created: $`\Delta x`$, $`\Delta t`$, $`m_c`$, $`\tau`$,
  $`k_BT/(m_c c_s^2)`$.

**Lattice parameters.** `getLatticeParametersInContext(context, dx, dt, tau)` returns the lattice
spacing, the lattice time step and the relaxation time, in the style of
`NonbondedForce::getPMEParametersInContext()`.

## 7. Fluctuating fluid (implemented on all platforms)

Without fluctuations the fluid receives thermal energy only from the reaction to the random forces on the
coupled particles. The particles then miss the thermal motion of the solvent: their diffusion coefficient is
about $`k_BT/(m\gamma)`$ instead of containing the hydrodynamic contribution, and they are colder than the bath, more
so with the centred drag (section 2). `setFluidFluctuations(true)` gives the fluid thermal fluctuations of its
own, at the temperature of `setTemperature()`: particles and fluid share one heat bath. It works with both
coupling schemes; with `NVE` the particles have no random force and are thermalized only by the fluid. The
default is off. With the fluctuations off, or on at zero temperature, the run is that of the deterministic model,
bit for bit (`testFluctuationsAtZeroTemperature`).

**Model: ghost-mode filtered fluctuating lattice Boltzmann (GMF-FLBM [17]).** The regularized
collision of section 1 is already its deterministic part: it rebuilds the non-equilibrium populations from
the second moment alone, so the ghost moments (those above the stress) leave the collision at zero, as if they
relaxed with rate 1, and they carry no deterministic memory. The fluctuating model adds to the post-collision
populations of each fluid node, before streaming, the random part

```math
\begin{aligned}
\xi_q &= w_q \sum_{k=4}^{18} \frac{e_k(\mathbf c_q)}{b_k}\,\phi_k r_k,\\
\phi_k &= \sqrt{\mu\rho\, b_k\,\omega\,(2 - \omega)} &&\text{for the six stress modes, } k = 4\dots 9,\\
\phi_k &= \sqrt{\mu\rho\, b_k} &&\text{for the nine ghost modes, } k = 10\dots 18,
\end{aligned}
```

with $`r_k`$ fifteen independent normal numbers $`N(0, 1)`$, $`\rho`$ the density of the node, $`\omega = 1/\tau`$
and $`\mu = k_BT/c_s^2`$ in lattice units. The $`e_k`$ are the polynomials of the orthogonal D3Q19 basis of Lulli et
al. [18], orthogonal with the weights $`w_q`$,
$`\sum_q w_q\, e_k(\mathbf c_q)\, e_l(\mathbf c_q) = b_k\,\delta_{kl}`$, with $`c_s^2 = 1/3`$:

| $`k`$ | $`e_k(\mathbf c)`$ | $`b_k`$ |
|---|---|---|
| 0 | $`1`$ | 1 |
| 1-3 | $`c_x`$, $`c_y`$, $`c_z`$ | 1/3 |
| 4-6 | $`c_x^2 - c_s^2`$, $`c_y^2 - c_s^2`$, $`c_z^2 - c_s^2`$ | 2/9 |
| 7-9 | $`c_x c_y`$, $`c_x c_z`$, $`c_y c_z`$ | 1/9 |
| 10-12 | $`c_y\,(c_x^2 - c_s^2)`$, $`c_z\,(c_x^2 - c_s^2)`$, $`c_x\,(c_y^2 - c_s^2)`$ | 2/27 |
| 13 | $`c_x\,(c_y^2 + 2c_z^2 - 3c_s^2)/2`$ | 1/18 |
| 14 | $`c_y\,(c_x^2 + 2c_z^2 - 3c_s^2)/2`$ | 1/18 |
| 15 | $`c_z\,(c_x^2 + 2c_y^2 - 3c_s^2)/2`$ | 1/18 |
| 16 | $`c_x^2 c_y^2 - c_s^2\,(c_x^2 + c_y^2) + \tfrac12 c_s^2 c_z^2 + \tfrac12 c_s^4`$ | 7/162 |
| 17 | $`\tfrac27 c_x^2 c_y^2 + c_x^2 c_z^2 - \tfrac97 c_s^2 c_x^2 + \tfrac3{14} c_s^2 c_y^2 - \tfrac67 c_s^2 c_z^2 + \tfrac9{14} c_s^4`$ | 5/126 |
| 18 | $`\tfrac25 c_x^2 c_y^2 + \tfrac25 c_x^2 c_z^2 + c_y^2 c_z^2 - \tfrac3{10} c_s^2 c_x^2 - \tfrac65 c_s^2\,(c_y^2 + c_z^2) + \tfrac9{10} c_s^4`$ | 1/30 |

The same polynomials, written with the Hermite polynomials of the lattice velocities ($`c_s^2 = 1/3`$; for
$`a \ne b`$, without sums over repeated indices):
$`H^{(1)}_a = c_a`$, $`H^{(2)}_{aa} = c_a^2 - c_s^2`$, $`H^{(2)}_{ab} = c_a c_b`$,
$`H^{(3)}_{aab} = (c_a^2 - c_s^2)\,c_b`$ and $`H^{(4)}_{aabb} = (c_a^2 - c_s^2)(c_b^2 - c_s^2)`$:

| $`k`$ | Sector | $`e_k`$ with Hermite polynomials | $`b_k`$ |
|---|---|---|---|
| 0 | density | $`1`$ | 1 |
| 1-3 | momentum | $`H^{(1)}_x`$, $`H^{(1)}_y`$, $`H^{(1)}_z`$ | 1/3 |
| 4-6 | stress | $`H^{(2)}_{xx}`$, $`H^{(2)}_{yy}`$, $`H^{(2)}_{zz}`$ | 2/9 |
| 7-9 | stress | $`H^{(2)}_{xy}`$, $`H^{(2)}_{xz}`$, $`H^{(2)}_{yz}`$ | 1/9 |
| 10-12 | ghost | $`H^{(3)}_{xxy}`$, $`H^{(3)}_{xxz}`$, $`H^{(3)}_{yyx}`$ | 2/27 |
| 13 | ghost | $`\tfrac12 H^{(3)}_{yyx} + H^{(3)}_{zzx}`$ | 1/18 |
| 14 | ghost | $`\tfrac12 H^{(3)}_{xxy} + H^{(3)}_{zzy}`$ | 1/18 |
| 15 | ghost | $`\tfrac12 H^{(3)}_{xxz} + H^{(3)}_{yyz}`$ | 1/18 |
| 16 | ghost | $`H^{(4)}_{xxyy} + \tfrac16 H^{(2)}_{zz}`$ | 7/162 |
| 17 | ghost | $`\tfrac27 H^{(4)}_{xxyy} + H^{(4)}_{xxzz} + \tfrac16 H^{(2)}_{yy} + \tfrac1{21} H^{(2)}_{zz}`$ | 5/126 |
| 18 | ghost | $`\tfrac25 H^{(4)}_{xxyy} + \tfrac25 H^{(4)}_{xxzz} + H^{(4)}_{yyzz} + \tfrac16 H^{(2)}_{xx} + \tfrac1{15} H^{(2)}_{yy} + \tfrac1{15} H^{(2)}_{zz}`$ | 1/30 |

The two tables give the same values on the 19 velocities (checked in exact rational arithmetic, with the norms
$`b_k`$ and the orthogonality). Up to $`k = 12`$ each polynomial is one component of a Hermite tensor; from
$`k = 13`$ they are combinations orthogonalized on the lattice, because the Hermite polynomials of third and fourth
order are not all orthogonal to each other on D3Q19, nor those of fourth order to those of second order
($`\langle H^{(4)}_{xxyy}, H^{(2)}_{zz}\rangle = -1/27`$, which is why $`k`$ = 16 to 18 contain second-order terms),
and $`H^{(3)}_{xyz} = c_x c_y c_z`$ vanishes on every D3Q19
velocity. So the norms must be computed from the discrete scalar product: $`b_k = n!\,c_s^{2n}/\kappa`$ (order
$`n`$, multiplicity $`\kappa`$ of the component) holds up to $`k = 12`$, not for the combinations ($`b_{13} = 1/18`$,
where one cubic component with multiplicity 3 would have $`2/27`$). All the third-order modes are ghost modes.

Each moment $`m_k = \sum_q e_k(\mathbf c_q)\, f_q`$ receives $`\phi_k r_k`$. The polynomials are evaluated on the
velocities, so they do not depend on the ordering of the populations (`D3Q19::mode()` and `D3Q19::fluctuation()` in
`openmmapi/include/internal/D3Q19.h`).

**Why these amplitudes.** In equilibrium the populations of a node fluctuate independently, with
$`\langle\delta f_q\,\delta f_r\rangle = \mu\rho\, w_q\,\delta_{qr}`$, so a moment has the variance
$`\langle\delta m_k^2\rangle = \mu\rho\, b_k`$: density $`\mu\rho`$, momentum $`\rho k_BT`$ per component
(equipartition for the mass $`\rho`$ of the node). A stress mode relaxes as
$`m_k \to (1 - \omega)\, m_k + \phi_k r_k`$, whose stationary variance is $`\mu\rho\, b_k`$ only if
$`\phi_k^2 = \mu\rho\, b_k\,[1 - (1 - \omega)^2] = \mu\rho\, b_k\,\omega\,(2 - \omega)`$; a ghost mode is replaced
by $`\phi_k r_k`$, so $`\phi_k^2 = \mu\rho\, b_k`$ (Dünweg, Schiller and Ladd [19]). The density and the
momentum ($`k = 0\dots 3`$) receive nothing: by orthogonality $`\sum_q \xi_q = 0`$ and
$`\sum_q \mathbf c_q\,\xi_q = 0`$, so the noise conserves the mass and the momentum of every node exactly, and the
removal of the fluid momentum is unchanged, while the Mach number check sees the thermal velocities of the nodes
(section 6). They fluctuate through the stress and the ghost modes, which streaming couples to them (the stress at
leading order in the wave vector, the ghost modes at shorter wavelengths).

**Units.** $`\mu = k_BT/c_s^2 = 3k_BT`$, with $`k_BT`$ in lattice units $`k_BT\,\Delta t^2/(m_c\,\Delta x^2)`$ and
$`m_c = \rho_0\,\Delta x^3`$ the mass of a cell (section 3). For water at 300 K, $`\Delta x`$ = 0.5 nm and
$`\Delta t`$ = 0.01 ps: $`m_c`$ = 75.3 Da, $`k_BT`$ = 1.3e-5 in lattice units and a thermal Mach number
$`\sqrt{k_BT}/c_s`$ = 0.006. The populations are stored as deviations $`f - w`$ (section 4), so fluctuations of
order 1e-3 keep their precision.

**Random numbers.** On the Reference platform the fifteen normal numbers of a node come from the generator of the
force (OpenMM's SFMT, seeded with `setRandomNumberSeed()`, which also draws the random forces on the particles),
node after node in index order, after the coupling of the step. The force evaluations between steps draw only the
random forces of the next step, which come after the fluid numbers of the current step in any case, so they do not
change the sequence. The checkpoint of the force (`createCheckpoint()`) contains the state of the generator, so a
restarted run is identical to an uninterrupted one. The CUDA, OpenCL and HIP platforms draw them from OpenMM's
random numbers of the Context, as they do for the particles: in every step, after those of the particles, four
float4 per node (`IntegrationUtilities::prepareRandomNumbers(4*numNodes)` without boundary nodes, 16 normal numbers
of which 15 are used, in single precision whatever the precision of the platform), with the coefficients
$`w_q\, e_k(\mathbf c_q)/\sqrt{b_k}`$ in an array of the kernel; OpenMM's checkpoints contain the state of that
generator. The buffer of the random numbers grows to 64 bytes per node (and 64 or 80 per boundary node, below), already when
the Context is created: OpenMM's checkpoints write the buffer as it is but read it back with the size it has in the
Context that loads them, so a Context created for a restart must have the full size before the first step (with
OpenMM 8.3.1, a buffer grown only in the first step made the restart differ from the uninterrupted run; with 8.6.1
it did not). The boundary nodes of regularized walls and open faces (section 1) draw more normal numbers for the
random part of their rebuilt populations: on the Reference platform after those of the collision, in the order of the
boundary nodes, fifteen each, and nineteen for the nodes of regularized walls and `DensityVelocity` faces (below,
Walls and faces with a fluctuating fluid); on the other platforms four float4 per boundary node, or five when the
lattice has such nodes, after those of all the nodes, in the same buffer
(`prepareRandomNumbers(4*numNodes + stride*numBoundaryNodes)`, stride 4 or 5). At zero temperature no numbers are
drawn and nothing is added. Cost on an NVIDIA A100 (CUDA, mixed precision, fluid with one coupled particle): 60, 169
and 1116 us per step without fluctuations and 77, 240 and 1590 us with them on lattices of $`32^3`$, $`64^3`$ and
$`128^3`$ nodes, that is 28% to 43% more; most of it is the generation, writing and reading of the random numbers in
OpenMM's buffer. The platforms therefore draw different numbers, as for the particles: they agree with each other
through the statistics of the tests below, and without fluctuations or at zero temperature to rounding.

**Stability near $`\tau = 1/2`$.** Without fluid velocity the linearized model is a contraction: collision
multiplies every non-conserved mode by $`\lvert 1 - \omega_k\rvert \le 1`$ and streaming permutes the populations,
so the norm $`\sum_{\mathbf x}\sum_q \delta f_q^2/w_q`$, summed over the nodes, cannot grow (with periodic faces and
bounce-back walls, which also permute the populations; regularized walls and open faces are not covered by this
argument). The fluctuating fluid nevertheless becomes unstable close to
$`\tau = 1/2`$, through the nonlinear terms of the equilibrium: the thermal velocities act as local flows at a grid
Reynolds number $`u_{\mathrm{th}}\,\Delta x/\nu`$, with $`u_{\mathrm{th}} = \sqrt{3k_BT}`$ in lattice units. On a
$`64^3`$ lattice over $`10^5`$ steps (CUDA, mixed precision; the same in double precision and on the Reference
platform) the Mach number exceeds the limit within a few thousand steps for $`\tau \le 0.501`$ at $`k_BT = 1/3000`$
(the value of [17]), $`\tau \le 0.5005`$ at $`k_BT = 10^{-4}`$ and $`\tau = 0.5001`$ at
$`k_BT = 1.3\cdot 10^{-5}`$ (water at $`\Delta x`$ = 0.5 nm and $`\Delta t`$ = 0.01 ps); above these values it is
stable. The limit is a grid Reynolds number between about 50 and 100. The same initial thermal state without noise
is unstable only at $`\tau`$ = 0.5001 and 0.5002 at $`k_BT = 1/3000`$ and at 0.5001 at $`k_BT = 10^{-4}`$, because
its velocities decay. Ref. [17] uses the D3Q27 lattice, which stays stable down to $`\tau = 0.5001`$ at
$`k_BT = 1/3000`$ ($`256^3`$ nodes, $`5\times 10^5`$ steps, another code and no Mach number limit): D3Q19 with the
regularized collision may have less margin, a hypothesis that these runs do not isolate. Close to the limit the
fluctuations are also too large at long wavelengths
(`docs/validation.md`, Fluctuating fluid). Water at $`\Delta x`$ = 0.5 nm has $`\tau = 0.62`$ at
$`\Delta t`$ = 0.01 ps (0.52 at 2 fs) and $`k_BT \le 1.3\cdot 10^{-5}`$, far from the limit; finer lattices give
larger $`k_BT`$ (below), and the warning for $`\tau`$ below 0.505 (section 6) covers the range of $`\tau`$.

**Size of the fluctuations.** The fluctuating lattice Boltzmann method holds only small fluctuations: with large ones
the nonlinear terms of the equilibrium make it unstable (above). Their size on the lattice is $`k_BT`$ in lattice
units, $`k_BT\,\Delta t^2/(m_c\,\Delta x^2)`$, which at a given temperature and density goes as
$`\Delta t^2/\Delta x^5`$, or the thermal Mach number

```math
\mathrm{Ma}_{\mathrm{th}} = \frac{\sqrt{k_BT/m_c}}{c_s} = \sqrt{3k_BT}\ \text{(lattice units)},
\qquad c_s = \frac{\Delta x}{\sqrt3\,\Delta t},
```

the r.m.s. velocity of a node along one axis over the speed of sound of the lattice, which is also the r.m.s. relative
fluctuation of the density of a node, $`\langle\delta\rho^2\rangle/\rho_0^2 = k_BT/(m_c c_s^2)`$. Both depend on
the temperature, the density, $`\Delta x`$ and $`\Delta t`$, not on the speed of sound of the real fluid. The lattice
fluid has the speed of sound of the lattice, 28.9 nm/ps with $`\Delta x`$ = 0.5 nm and $`\Delta t`$ = 0.01 ps,
against about 1.5 nm/ps for water: its velocity fluctuations are those of the temperature (equipartition,
$`\langle u_a^2\rangle = k_BT/m_c`$), its density fluctuations those of a fluid much less compressible than water,
smaller by $`(1.5/28.9)^2`$ = 0.0027. Giving the lattice the speed of sound of water would need
$`\Delta t`$ = 0.19 ps and $`k_BT = 4.9\cdot 10^{-3}`$ in lattice units, beyond the validated range; what matters is
that the fluctuations stay small enough for the method. When a Context with fluid fluctuations is created at
$`T > 0`$, the force prints $`k_BT`$ in lattice units and $`\mathrm{Ma}_{\mathrm{th}}`$ (with the domain
decomposition rank 0 only), and a warning if $`k_BT`$ exceeds 1/3000 ($`\mathrm{Ma}_{\mathrm{th}}`$ = 0.032), the
largest value validated (`docs/validation.md`, Fluctuating fluid), at which the fluid is already unstable for
$`\tau \le 0.501`$. Water at 300 K:

| $`\Delta x`$ | $`\Delta t`$ | $`m_c`$ | $`k_BT`$ (lattice units) | $`\mathrm{Ma}_{\mathrm{th}}`$ |
|---|---|---|---|---|
| 1 nm | 0.284 ps | 602 Da | 1/3000 | 0.032 |
| 0.5 nm | 0.01 ps | 75.3 Da | $`1.3\cdot 10^{-5}`$ | 0.0063 |
| 0.25 nm | 0.01 ps | 9.4 Da | $`4.2\cdot 10^{-4}`$ (warning) | 0.036 |

**Particles in the fluctuating fluid: use the centred drag.** The linear-response argument of section 2 (Temperature
with a fluid without fluctuations) gains a term. Let the velocity of the node be
$`\mathbf u = \mathbf u_{\mathrm{th}} - y\mathbf F`$, with $`\mathbf u_{\mathrm{th}}`$ the thermal velocity of the
fluid and $`y`$ the self-mobility with which the node answers the force $`\mathbf F`$ of the particle within the
drag (section 2, Self-mobility). The thermal velocity adds the random force $`\zeta\mathbf u_{\mathrm{th}}`$, whose
strength the fluctuation-dissipation theorem of the fluid sets through the self-mobility $`y_{\mathrm{th}}`$ that
the thermal flows carry, and the kinetic temperature becomes

```math
T_p = T\,\frac{1 + \zeta y_{\mathrm{th}}}{1 + \zeta y}.
```

It is $`T`$ only for the drag whose $`y`$ equals $`y_{\mathrm{th}}`$. The measurements show that this is the centred
drag: its particles have the right temperature at half steps for every friction and time step tried, their velocity
autocorrelation equals the response to a kick computed with the same drag (fluctuation-dissipation theorem for the
dynamics), and their diffusion coefficient follows the Einstein relation with the mobility of the same drag,
$`D = k_BT\,(1/\zeta + y_{\mathrm{centred}})`$. The explicit drag misses the response of the cell within the step,
$`y_{\mathrm{explicit}} = y_{\mathrm{centred}} - \Delta t/(2m_c)`$, so its particles are too hot:

```math
\frac{T_{\mathrm{explicit}}}{T} = 1 + \frac{\gamma\Delta t\, m}{2m_c\,(1 + \zeta y_{\mathrm{explicit}})},
```

the mirror image of the deficit without fluctuations. Measured on CUDA (mixed precision; stochastic tests T2
and T6 with the fluctuating fluid, `docs/validation.md`), with $`y`$ measured as in section 2:

| System | $`m/m_c`$ | $`\gamma\Delta t`$ | `Explicit`, full step | predicted | `Centered`, half step |
|---|---|---|---|---|---|
| 100 free particles of 100 Da (T2), $`\gamma`$ = 10/ps, $`\Delta t`$ = 0.005 ps | 1.33 | 0.05 | 309.2 K | 309.6 K | 299.5 K |
| same, $`\Delta t`$ = 0.01 ps | 1.33 | 0.1 | 319.0 K | 319.4 K | 299.3 K |
| same, $`\Delta t`$ = 0.02 ps | 1.33 | 0.2 | 340.7 K | 339.7 K | 300.7 K |
| 64 free particles of 1000 Da (T6), $`\gamma`$ = 1/ps, $`\Delta t`$ = 0.01 ps | 13.3 | 0.01 | 318.4 K | 319.3 K | 298.9 K |
| same, $`\gamma`$ = 5/ps | 13.3 | 0.05 | 388.7 K | 385.8 K | 299.5 K |
| same, $`\gamma`$ = 10/ps | 13.3 | 0.1 | 466.7 K | 450.5 K | 300.2 K |

The diffusion coefficient now contains the hydrodynamic contribution of the thermal flows and is the same for both
drags, $`D = k_BT\,(1/\zeta + y_{\mathrm{centred}})`$ within 2%: the thermal flows move the particle with the
self-mobility of the centred drag. With `setFluidFluctuations(true)` the centred drag is therefore the scheme to
use, with the temperature of the half steps (`LBMTemperatureReporter`); the explicit drag is accurate only when
$`\gamma\Delta t\, m/(2m_c)`$ is small. When a Context is created with fluid fluctuations, the explicit drag,
coupled particles, the `EulerMaruyama` scheme, $`T > 0`$ and a friction that is not zero, a warning on stderr gives that bound
for the heaviest coupled particle.

**Walls.** The halfway bounce-back (section 1), done by the fluid nodes next to the walls, is a permutation of
populations: it neither dissipates nor needs noise, and it is unchanged. A population comes back from the wall with
the random part that the fluid node drew for it in its collision, so the wall returns the fluctuations it receives
and adds no independent noise of its own, while the velocity stays no-slip. Since the permutation preserves, within
the linearized model, the equilibrium covariance of the populations (variance $`\mu\rho w_q`$ for each, with
$`w_q = w_{\bar q}`$), the fluctuations next to the wall are those of the bulk at every distance
(`docs/validation.md`, Walls and open faces, Fluctuations next to the walls). The fluid of the plugin is isothermal:
the temperature enters only through the amplitude of the noise, and the walls have no temperature and no energy
balance of their own. The absence of an independent noise at the wall is therefore a property of the populations
returned by the bounce-back, not a thermal accommodation coefficient, which in kinetic theory describes how far the
molecules re-emitted by a surface take its temperature, and which this model does not define. The plugin has no
parameter for a noise or a temperature of the walls. The regularized walls of section 1, and the open faces, rebuild
the populations that come from the solid nodes (or from beyond the face) with a random part drawn on purpose and
with the stress of $`\mathbf x`$ (below).

**Walls and faces with a fluctuating fluid** (version 0.5.0). The populations that a boundary node $`\mathbf x`$
rebuilds (section 1) are those of a node beyond the boundary, so with a fluctuating fluid they take a random part
too. For the state of the fluid at equilibrium (each population of each node independent, with the variance
$`\mu\rho w_q`$) to stay unchanged by a step, the rebuilt populations $`f_U`$ ($`U`$ the unknown directions) must have
that covariance themselves and no correlation with the populations that $`\mathbf x`$ keeps or sends into the fluid
in its collision. Linearized about rest, with $`W = \mathrm{diag}(w_q)`$ and the projectors $`P_0`$, $`P_1`$, $`P_2`$,
$`P_G`$ on the density, the momentum, the stress and the ghost modes (orthogonal with the weights $`w_q`$), a
regularized wall or a `DensityVelocity` face rebuilds
$`f_U = (1-\omega)\,[P_2 f(\mathbf x)]_U + \eta_U`$ (plus the parts that do not fluctuate), while $`\mathbf x`$ sends
$`f^* = (P_0 + P_1 + (1-\omega)P_2)\,f(\mathbf x) + n_x`$, with the random part $`n_x`$ of its collision of covariance
$`\mu\rho(\omega(2-\omega)P_2 + P_G)W`$. The two conditions give

```math
\eta_U = -c\,[P_2\,n_x]_U + \zeta_U ,\qquad c = \frac{(1-\omega)^2}{\omega(2-\omega)} ,\qquad
\mathrm{Cov}(\zeta) = \mu\rho\,(I - c\,P_2)\,W :
```

the rebuilt populations subtract $`c`$ times the stress part of the random part of the collision of $`\mathbf x`$ (the
stress of $`\mathbf x`$, which they copy with the factor $`1 - \omega`$, is also sent into the fluid), and add the random
part $`\zeta`$ of a node at equilibrium, whose density, momentum and ghost modes have the amplitude $`\sqrt{\mu\rho}`$
and whose stress modes have $`\sqrt{\mu\rho(1-c)}`$ (`D3Q19::equilibriumFluctuation()`, 19 normal numbers per boundary
node and step, five float4 on the GPU platforms; the stress part of the collision of $`\mathbf x`$ is read again from
its own normal numbers). For regularized walls the density of the wall from the mass balance takes back the part of
$`\eta`$ along $`w_U`$, and the condition still holds. This realization of $`\zeta`$ is real for $`c \le 1`$, that
is $`(1-\omega)^2 \le 1/2`$, $`0.586 \le \tau \le 3.41`$. It is a limit of the construction, not of the condition:
only the covariance of the rebuilt directions, $`\mu\rho\,[(I - c\,P_2)\,W]_{UU}`$, is required, and it stays
positive semidefinite up to $`c = 2`$ for a plane boundary ($`0.551 \le \tau \le 5.45`$), $`c = 1.21`$ at an edge and
$`c = 1.14`$ at a corner. Outside the interval the force sets the independent stress amplitude to zero and keeps the
correlated part $`-c\,[P_2 n_x]_U`$, so the stress part of the rebuilt populations has $`c`$ times its equilibrium
variance and the fluid next to these boundaries is too hot, more and more as $`\tau`$ approaches 1/2: on the first
fluid plane next to a regularized wall the variance of the tangential momentum is 14% above its equilibrium value at
$`\tau = 0.55`$ and 70% above at $`\tau = 0.52`$ (plugin, Reference platform, $`k_BT = 10^{-4}`$; the linear model
of the step gives the same, about 1% at $`\tau = 0.58`$ and 9% at $`\tau = 5`$, and similar values next to
`DensityVelocity` faces). The force prints a warning. At $`\tau = 1`$, $`c = 0`$: on `DensityVelocity` faces
independent random numbers of variance $`\mu\rho w_q`$ for each rebuilt population; on regularized walls the mass
balance replaces their component along $`w_U`$, so the covariance is still $`\mu\rho W_{UU}`$ but the populations are
not independent. The deterministic boundary conditions are unchanged, and so
is every run without fluctuations. Up to version 0.4.0 the rebuilt populations took the random part of a collision,
$`[n]_U`$, without the density and momentum parts and without the correlation: the tangential velocity of the first
fluid node next to a regularized wall was 4.6% cooler (with that random part, the plane of a `DensityVelocity` face
would be 38% cooler across it).

The derivation was checked with an exact linear model of the step of the Reference platform (linearized about rest,
one column of nodes for each wave vector along the boundary, stationary covariance from the discrete Lyapunov
equation, the step itself checked against the plugin to the nonlinear remainder): with this random part the stationary
state is the equilibrium one to $`10^{-14}`$ for every wave vector at $`\tau`$ = 0.62, 1 and 1.5, also on the plane of
the face, with the conserved quantities of the lattice (mass and staggered momentum) next to walls as with the
bounce-back. The fluctuating runs agree with it (`docs/validation.md`, Fluctuations next to walls and open faces).

The other open faces keep the random part of a collision. A `Velocity` face cannot hold the equilibrium exactly with
the face on its nodes: the mass balance makes the rebuilt populations carry the mass of the outgoing populations that
arrived in the same step, so the density of the face node fluctuates more than at equilibrium (about 4/3 of it with
the D3Q19 weights) whatever the random part; only the halfway placement of the bounce-back avoids this. A `Density`
face copies the velocity of $`\mathbf x`$ into its rebuilt populations, and the exact model shows that no random part
can then hold the equilibrium: any copy of the fluctuations of the normal velocity, and more than about half of those
of the tangential velocity at $`\tau = 0.62`$, excites the slow modes next to the face (the mean velocity of the planes
far above the temperature). Since a boundary that reads only the present state of its node cannot tell a slow
deterministic change of the velocity from a thermal fluctuation, a `Density` face at equilibrium needs either a memory
of the mean flow or a different rule for the populations that enter; this is open (the exponential mean of the
velocity of the node, tried in the model, holds the equilibrium only when it is longer than the viscous time of the
whole box). Until it is solved, a `Density` face is an error with fluid fluctuations, at any temperature, when the
Context is created: `DensityVelocity` faces, at equilibrium, and `Velocity` faces, with the limit above, remain.

**Tests** (`tests/TestLBMFluctuations.h`, all platforms and precisions).
- A lattice of a single node, which streams every population back to itself: mass and momentum stay those of the
  start to 1e-15 (2e-6 in single precision, the resolution of the stored populations), and over 20000 steps the
  moments $`k = 4\dots 18`$ have the variance $`\mu b_k`$ within 5% and are uncorrelated with each other, for
  $`\tau = 1`$ (new values at every step) and $`\tau = 0.8`$ (stress modes with memory).
- A fluid at rest on an 8x8x8 lattice, after 300 steps: the variances of the density, of the momentum and of the
  moments $`k = 4\dots 18`$ of a node are $`\mu\rho`$, $`\rho k_BT`$ and $`\mu\rho\, b_k`$ within 5%, for $`\tau`$ =
  0.8 and 2.5; the total mass and momentum are conserved to 1e-13 (1e-5 in single precision).
- The spectrum of the velocity fluctuations on an 8x8x8 lattice at $`\tau = 1`$: the velocity of `getFluidFields()`,
  minus the mean velocity of each sample, is Fourier transformed, and its longitudinal and transverse parts are
  white, $`k_BT/\rho`$ and $`2k_BT/\rho`$ within 5% at long, medium and short wavelengths, at rest, in a uniform
  flow and in a fluid accelerated by a body force (the mean velocity, which grows with time, is subtracted).
- With the fluctuations switched on at zero temperature the run is identical, bit for bit, to the run without
  them; runs with the same seed are identical, also with force evaluations between steps; a different seed
  gives a different run; a run restarted from the checkpoints is identical to the uninterrupted one; with the
  `NVE` scheme a fluctuating fluid sets particles at rest in motion.
- Validation on an NVIDIA A100 (`docs/validation.md`, Fluctuating fluid and Stochastic tests): equilibrium spectra
  of all 19 moments on $`64^3`$ nodes for $`\tau`$ from 0.505 to 100, with a protocol adapted from [17] (for
  $`\tau \ge 0.55`$ the equilibration ratio ER (measured over expected variance) per node within 0.5% of 1, and $`\mathrm{ER}(\lvert\mathbf k\rvert)`$ within 1.6% from
  the fourth shell on); decay of the thermal shear and sound modes as in the deterministic model; stability near
  $`\tau = 1/2`$ (above); coupled particles with both drags (above).

## 8. Domain decomposition (implemented on all platforms)

`setDomainDecomposition(px, py, pz)` divides the lattice into $`p_x p_y p_z`$ blocks, one per MPI rank of
`MPI_COMM_WORLD`, for runs of the same script in several processes. Rank $`r = c_x + p_x(c_y + p_y c_z)`$ owns the
block with coordinates $`(c_x, c_y, c_z)`$; along an axis of $`n`$ nodes block $`c`$ holds the nodes
$`[\lfloor nc/p\rfloor, \lfloor n(c + 1)/p\rfloor)`$, so blocks differ by at most one node. A 0 lets
`MPI_Dims_create` choose, with the most domains along z, then y (dividing x costs more on the GPUs,
`docs/validation.md`); the product must be the number of ranks, and an axis cannot have more domains than nodes. All
MPI calls are in `openmmapi/src/LBMDecomposition.cpp`, the only file that includes `mpi.h`, whose MPI code is compiled
only with the CMake option `OPENMM_LBM_MPI`; without it, or with one domain, nothing changes.

**Reference platform** (the fluid, walls, open faces and coupled particles).
- The arrays cover the whole lattice on every rank, and each rank advances only the nodes it owns: moments,
  collision and streaming, bounce-back, rebuilt boundary nodes. The Reference platform is the platform of
  correctness, so it keeps the global indices, the periodic wrap and the arithmetic of one domain; the GPU
  platforms keep only their block and one or two layers of halo nodes (below).
- Each rank sends to rank $`r`$ the populations it pushed into fluid nodes of $`r`$ and receives those that the
  other ranks pushed into its nodes, which is all the communication of a step. Both sides list the slots in the
  order of (node, $`q`$), built once when the Context is created. The communication overlaps the computation: the
  rank first collides and streams the frame of its block (the nodes that push into other ranks), starts the sends
  and receives without blocking (`MPI_Isend`, `MPI_Irecv`), collides and streams the interior, and then waits
  (`MPI_Waitall`) before the walls and the boundary nodes, which read the received populations. With a fluctuating
  fluid the normal numbers of all the nodes of the rank are drawn first, in node order, so that the order of the two
  groups does not change them.
- The populations pushed into solid nodes are not exchanged: the fluid node next to a wall finds, on its own rank,
  what it pushed into the solid node, also when the solid node belongs to another rank, so the bounce-back and the
  rebuilt boundary nodes need no communication (section 1: they use only the populations of the node and the solid
  slots it wrote). The slots of a solid node therefore differ between ranks; they are not part of the state of
  the fluid. Populations that leave through an open face are not exchanged either: the face node of the other
  side rebuilds them.
- The sums of the removal of the fluid momentum and of the force on the walls are added on each rank and then in
  rank order (`MPI_Allgather`); the Mach number is the largest over the ranks (`MPI_Allreduce`): the result is the
  same on every rank and in every run with the same decomposition. `getWallForce()` and `getFluidMachNumber()`
  are therefore collective: every rank must call them.
- Each rank draws its own random numbers (fluctuating fluid, rebuilt boundary nodes) from the generator of the
  force, with the seed of rank 0 plus $`1000003\,r`$: the same seed on every rank would give the nodes of every
  block the same random numbers.
- Without the removal of the fluid momentum and without random numbers (no fluid fluctuations, and no random coupling
  force: temperature zero or the `NVE` coupling scheme) the fluid nodes are identical, bit for bit, to those of one
  domain, for any decomposition (`docs/validation.md`, Domain decomposition). With the removal they agree to rounding,
  because the sum over the nodes is added in another order; with fluctuations the random numbers differ, so the
  agreement is statistical: the variances and spectra of the fluctuations, the planes at the borders of the blocks, the
  independence of the ranks and the temperature of particles that cross the domains agree with one domain within the
  statistical errors (`docs/validation.md`, Fluctuating fluid and particles across the domains).

**CUDA, OpenCL and HIP platforms** (everything that the Reference platform decomposes).
- Each rank stores only its block, plus one layer of halo nodes on each side along the divided axes (two with the
  `Keys` stencil, section 9): for a block of $`n_x \times n_y \times n_z`$ nodes divided along the three axes the
  arrays hold $`(n_x + 2)(n_y + 2)(n_z + 2)`$ nodes, in the layout of one domain (`platforms/common/src/kernels/lbmFluid.cc`). Along an axis that is not divided
  the block is the whole axis and the streaming wraps around within it, as with one domain. The memory of the fluid
  is divided among the ranks, and each node is computed with the arithmetic of one domain.
- The streaming pushes the populations that leave the block into the halo. After the collision of the frame of the
  block a kernel packs those that go to fluid nodes of other ranks into a buffer, in the precision of the populations
  (4 bytes each in single precision, 8 in mixed and double precision). On the CUDA platform, when the MPI library of
  every rank reads and writes the memory of the devices (CUDA-aware MPI, which Open MPI reports with
  `MPIX_Query_cuda_support()`), the populations for the ranks of the same node are sent from the device (`MPI_Isend`)
  as soon as they are packed, while the interior of the block collides, and those of these ranks are received into the
  buffer of the device: they go from GPU to GPU, over NVLink where the GPUs have it. The populations for and from the
  ranks of other nodes always go through the host, which was faster over InfiniBand for blocks of $`128^3`$ nodes
  (`docs/validation.md`): the buffer is copied to the host and sent, the interior collides meanwhile, and after
  `MPI_Waitall` the populations received are copied to the device. They are then unpacked at their slots, before the
  walls and the boundary nodes. The MPI library (UCX, under Open MPI) binds its transfers between devices to the CUDA
  context of the first one, while OpenMM gives every Context its own CUDA context and destroys it with the Context;
  with a second Context the transfers failed ("context is destroyed"). So only the first Context of a process that
  exchanges device memory does so, and the later ones go through the host, which a run with one Simulation never
  needs. The environment variable `OPENMM_LBM_DEVICE_MPI=0` makes every Context go through the host; OpenCL and HIP
  always do. The slots are listed in the order of (node, $`q`$) of the Reference platform, with the same rules for the
  solid nodes and the open faces: a population pushed into a solid node of the halo stays there, where the
  bounce-back of the node reads it. A rank sends one message to each rank it shares links with, at most 18 (6 faces
  and 12 edges: the D3Q19 lattice has no velocity along the diagonals of the cube), rather than exchanging along
  $`x`$, $`y`$ and $`z`$ in turn and forwarding the populations of the edges; the volume is the same to leading order
  (the staged exchange forwards the populations of the edges twice).
- OpenMM computes the size in bytes of an upload to the device as an `int` (`ComputeArray::upload()` and
  `uploadSubArray()`, OpenMM 8.3 to 8.6), which overflows beyond 2 GB: with one domain or with the decomposition, the
  populations of more than 14.1 million stored nodes per GPU (the block with its halo) in mixed and double precision
  (28.3 million in single precision) could not be uploaded, and the Context failed with `CUDA_ERROR_INVALID_VALUE`.
  They are uploaded in parts of 256 MB into a smaller array of the device, and each part copied into its place by a
  kernel. The plugin itself indexes the nodes and the populations with 32-bit integers, on every platform: the
  lattice must have fewer than $`2^{31}`$ nodes, and the 19 populations of a domain with its halo fewer than
  $`2^{31}`$ entries (at most 113025455 nodes, for example $`480^3`$ but not $`490^3`$ in one domain). Creating a
  Context beyond these limits is an error; dividing the lattice into more domains lifts the second one on the GPU
  platforms, while on the Reference platform every rank stores the whole lattice, which then must have fewer than
  113025455 nodes. The check counts one layer of halo nodes on each side of a divided axis: with the Keys stencil the
  GPU platforms store two, so a domain close to the limit can exceed it with Keys without an error.
- The sums of the removal of the fluid momentum and of the force on the walls, and the Mach number, are reduced over
  the block (on the device by work group or per node, then on the host) and then over the ranks as on the Reference
  platform. A fluctuating fluid draws its
  numbers from OpenMM's generator of the Context of each rank, seeded with the seed of rank 0 plus $`1000003\,r`$.
- The coupled particles follow the rules of the Reference platform (below). The coupling kernels find the nearest node
  in the whole lattice; the rank that owns it computes the coupling force and the reaction on the node, the other ranks
  set the force to zero and give the particle a sort key past all the nodes of the block, so that it enters no segment;
  the forces are summed over the ranks on the host. The sort key of a particle of another rank follows its nearest node
  in the lattice, $`(N_{\mathrm{block}} + \mathrm{node})\,N_p + i`$ with $`N_{\mathrm{block}}`$ the nodes stored by the
  rank, and is sorted by $`N_{\mathrm{block}} + \pi_{\mathrm{lattice}}(\mathrm{node})`$, with the permutation of section 2
  (Per-cell reaction on the GPU platforms) over the nodes of the lattice, rather than being one value for all those
  particles: OpenMM's `ComputeSort` puts the keys into buckets by value
  and sorts a bucket larger than a work group with a single work group, so with one value for the particles of the other
  ranks, most of them, the sort took most of a step (with $`10^5`$ particles on four GPUs, 8.7 ms per step, more than on
  one GPU). Summing the forces without blocking (`MPI_Iallreduce`) while the fluid advances was slower with many
  particles on several nodes, and was left out. Every rank reflects its copy of the particles with the mask of the whole
  lattice. The copies stay identical only if every rank computes the same forces of OpenMM: on the CUDA and HIP
  platforms some sums may depend on the order of the threads unless the platform property `DeterministicForces` is
  `true`, which a Context with more than one domain and coupled particles requires (checked when it is created). The
  OpenCL platform has no such property; the comparison of the copies would stop a run whose copies drift apart.
- The exchange of the halo of the density and the velocity (below): at the end of the step a kernel computes the moments
  of the populations (`computeFluidMoments`) and another (`packFields`) copies $`\rho - 1`$ and $`\mathbf j`$ of the
  nodes of the block that are in the halo of other ranks into a buffer; the host computes their fields as
  `getFluidFields()` does and sends them, so the copies are identical bit for bit to what the owner returns. It costs
  one more pass over the populations per step, and the transfer of the halo through the host, which keeps the fields of
  the nodes of the halo only.
- With the same platform and precision, the fluid nodes and the particles are identical bit for bit to those of one
  domain without the removal of the fluid momentum and without random numbers (`docs/validation.md`, Domain
  decomposition).

**Particles, errors, fields and state** (every platform).
- **Particles: replicated data.** Every rank has a Context with all the particles and integrates all of them; only
  the fluid is divided. The copies must stay identical on every rank. The rank that owns the nearest node of a
  coupled particle computes its coupling force (explicit or centred drag, section 2) and the reaction on that node;
  the other ranks set it to zero, and the forces are summed over the ranks (`MPI_Allreduce`). Each force has one
  contribution different from zero, so the sum is exact and the same on every rank. In a lattice step with the
  nearest node the sum waits until the collision of the interior of the block is queued on the device: the reactions
  on the nodes come from the forces of the rank, and the summed forces are needed only by the particles, so the device
  collides while the sum runs on the host (version 0.5.1). With an interpolation stencil the reactions need the forces
  of all the particles, and the sum comes right after the coupling. The particles of a node all
  belong to the rank of the node, so the centred drag, which couples them, needs nothing else; the other forces on a
  particle, which the centred drag reads, are the same on every rank. Every rank draws the random numbers of all the
  coupled particles from its own generator, and the force uses those of the owner. Every rank reflects its copy of
  the particles at the walls (the solid nodes are known everywhere), and rank 0 alone counts the momentum given to
  the wall.
- The copies stay identical only if nothing else draws different random numbers on different ranks. The integrator is a
  `VerletIntegrator`, which draws none (section 2); a System with an `AndersenThermostat` or a Monte Carlo barostat is
  refused with more than one domain. The positions and velocities must also start the same on every rank: velocities
  drawn at random need the same seed on every rank, for example `setVelocitiesToTemperature(T, seed)`. Copies that
  differ would give wrong results without any sign, so the plugin compares a hash of the bits of all positions and
  velocities over the ranks at the first lattice step and then with the period of the Mach number check
  (`setMachCheckFrequency()`), and stops with an error if they differ. The Reference platform, whose forces are always
  deterministic, checks every System; the CUDA, OpenCL and HIP platforms check when there are coupled particles, the
  only particles whose copies act on the fluid. The check costs about 7 ns per particle and one `MPI_Allreduce` of two
  numbers; `setParticleCopiesCheck(False)` turns it off, for timings.
- The coupling forces of the next step, which OpenMM evaluates between steps when a script asks for the forces
  (`getState(getForces=True)`, and `getState(getEnergy=True)`, because the `VerletIntegrator` needs the forces for the
  kinetic energy), are summed over the ranks too: like `getWallForce()`, such a call is collective.
- **Errors.** An error found by one rank only would leave the others waiting forever in the next communication.
  The checks that depend on the rank are collective: all ranks must run on the same platform with the same
  precision (the replicated particles would drift apart otherwise), which is checked when the Context is created;
  if a rank differs, every rank stops with the same error. The Mach number check uses the largest value over the
  ranks, and the comparison of the particles a hash compared over the ranks, so every rank stops at the same step.
  The other checks depend only on the System, the same on every rank. An exception in the script on one rank only
  (an error of the script, for example) cannot be made collective: the Python module `openmmlbm` then prints it and
  aborts every rank with `MPI_Abort` (its `sys.excepthook` prints the exception with the previous hook, then calls
  `LBMForce.abortMPI(1)`), as `python -m mpi4py` does, instead of leaving the others waiting.
- **Start and end of MPI.** The plugin initializes MPI on first use (`MPI_Init_thread` with `MPI_THREAD_FUNNELED`:
  only the main thread calls MPI), unless the program has done it, and then finalizes it. The Python module finalizes
  it as soon as the script ends (`atexit`), before the objects of the script, and with them the Contexts, are deleted;
  a C++ program finalizes it at the exit of the process. The order matters on several nodes: the MPI library (UCX,
  under Open MPI) registers the host buffers of the exchanges between nodes in the CUDA context of the Context, which
  OpenMM destroys with the Context, and finalizing MPI after that made UCX print hundreds of errors at the end of every
  run (`docs/validation.md`). MPI initialized by the program, for example by mpi4py, is finalized by the program.
- The MD part is not divided: every rank computes all the other forces of the System. This suits coarse-grained
  systems, in which the fluid dominates the cost.
- **Fields and state of the fluid.** `getFluidFields()`, `getFluidState()` and `setFluidState()` work on the domain of
  the rank (`getLocalDomain()`). The first two need no communication; `setFluidState()` is collective with more than one
  domain (it checks the size of the state on every rank and exchanges the halo, if on). The default keeps the data where
  they are, since gathering them would move the whole lattice to one rank (320 MB of populations for $`128^3`$ nodes, 20
  GB for $`512^3`$). The whole lattice is gathered on rank 0, or set from it, only on request (`gather=True`,
  `scatter=True`, with `MPI_Gatherv` and `MPI_Scatterv`), for tests and small lattices. With one domain the domain is
  the whole lattice and nothing changes. The kernels give the fields and the state of the domain of the rank only, with
  its halo on request, following the same rules on every platform (`CalcLBMForceKernel` in
  `openmmapi/include/LBMKernels.h`, the nodes of the extended domain from `LBMDecomposition::getDomainNodes()`);
  `LBMForceImpl` gathers or scatters them, so no rank holds the fields or the state of the whole lattice unless they are
  gathered on it.
- **Halo of the density and the velocity.** Observables that need the neighbours of a node, such as the gradient of the
  density or the vorticity, need on each rank the fields of the layer one node thick around its domain (the halo, 26
  neighbours with edges and corners). Two switches, off by default, exchange them at the end of every step, after the
  walls and the open faces, when the Context is created and when the state is set: `setDensityHaloExchange()` and
  `setVelocityHaloExchange()`. Each rank sends to each neighbouring rank the fields of its nodes in the halo of that
  rank, in index order, computed as for its own nodes, so the copies are identical bit for bit;
  `getFluidFields(halo=True)` returns them around the domain, without communication. Across periodic boundaries the halo
  wraps; beyond open faces it does not exist (NaN). The fields between steps are those of the populations at the end of
  the step, which are also those the next step starts from. With one domain the halo of an exchanged field comes from
  the lattice itself; the halo of a field that is not exchanged holds NaN. No observable of the plugin uses the halo
  yet.
- **Checkpoints and files of the fluid.** The files are independent of the decomposition: an array of the lattice is
  stored in the order of the node index $`i + n_x(j + n_y k)`$, and each rank writes or reads the nodes of its domain at
  their place in the one file, with collective MPI-IO (`LBMParallelFile` in `LBMDecomposition.cpp`: the file is seen
  through an `MPI_Type_create_subarray` of the domain, so that the rows of the domain along $`x`$ are contiguous both in
  the file and in memory); rank 0 writes the parts that every rank has, such as a header. Nothing is gathered on one
  rank, so the files work for lattices that do not fit in the memory of one rank. With one domain the same code writes
  with the standard library. A checkpoint file (`saveCheckpointFile()`) holds the populations (doubles, value by value:
  $`f_q`$ of every node, then $`f_{q+1}`$), the particles, which are the same on every rank (time, step count, box,
  positions, velocities, global parameters), and for every rank its OpenMM checkpoint and its own part of the state of
  the force: the random numbers already drawn for the next step, the force on the walls of the last step and, on the
  Reference platform, the state of the generator of the force. The random number generators belong to the Context of
  each rank and cannot be divided among the domains of another decomposition: OpenMM's generator on the GPU platforms
  keeps one state per thread (a number set by the device) and fills a buffer sized by the number of nodes of the
  domain, so its sequence depends on the domain, and it can be seeded only once. So a checkpoint
  loaded with the same decomposition continues the run bit for bit, rank by rank; with another decomposition the
  populations are restored exactly, the particles from their State, which needs no generator (exactly in double
  precision; in single precision a position outside the box is rounded to float when it is set again, in mixed
  precision only its last bits change), every
  rank keeps the generator of its new Context, and the run continues with new random numbers. Without random numbers (no
  fluctuations, temperature zero) the run does not depend on the decomposition, so it continues as the uninterrupted
  one: exactly in double precision; in mixed and single precision to rounding, because OpenMM keeps the positions in
  float wrapped into the box (with a correction in mixed precision) and rebuilds that representation from the positions
  it is given, so its last bits may differ from those of the uninterrupted run. The slots of the solid nodes are not
  saved beyond what the owner of each node holds: as above, they are not part of the state of the fluid. The VTK files
  of `LBMVTKReporter` follow the same scheme (`writeFluidFile()`): the head and the tail of the XML from rank 0, the
  arrays of the density, the velocity and the solid nodes from every rank, so they are the same files, byte for byte, as
  with one domain.

## 9. Interpolation stencils (implemented on all platforms)

Since version 0.5.0 a particle can be coupled to several nodes around it, as in Ahlrichs and Dünweg [5] and in the
immersed boundary method [30]. This section gives the model and its derivation. Both drags with the three kernels are
implemented on every platform (Reference, CUDA, OpenCL, HIP), with one domain and with the domain decomposition, with
periodic and open faces (`setInterpolationStencil()`). The coupling
of sections 2 and 8 uses the nearest node, which remains the default. The properties stated below were checked
with linear models of the lattice (the fluid of section 1 linearized about rest, on a periodic lattice, with the
particles at fixed positions) and then measured with the plugin on the Reference platform (`docs/validation.md`,
Interpolation stencils).

**Interpolation and spreading.** A particle at $`\mathbf X`$ sees the fluid velocity interpolated from the nodes
$`\mathbf x_j`$ around it, and the reaction of its drag is spread on the same nodes with the same weights:

```math
\mathbf u(\mathbf X) = \sum_j \xi_j\,\mathbf u_j,\qquad
\mathbf G_j = \rho_j\mathbf g - \sum_k \xi_{jk}\,\mathbf F_k,\qquad
\xi_j = \phi\Bigl(\frac{X - x_j}{\Delta x}\Bigr)\,\phi\Bigl(\frac{Y - y_j}{\Delta x}\Bigr)\,\phi\Bigl(\frac{Z - z_j}{\Delta x}\Bigr),
```

where $`\mathbf G_j`$ is the force on node $`j`$ and $`\xi_{jk}`$ the weight of node $`j`$ for particle $`k`$. The
velocity of a node is the one that the drag uses today at the nearest node: $`\mathbf u_j = \mathbf j_j/\rho_j`$ for
the explicit drag and $`\mathbf u_j = (\mathbf j_j + \mathbf G_j/2)/\rho_j`$ for the centred drag (section 2, Drag
schemes). A solid node of a stencil is a wall at rest of infinite mass: its velocity is zero and its share of the
reaction goes to the wall, which extends the rule of the nearest node (section 2, Walls). The nearest node is the
kernel $`\phi(r) = 1`$ for $`-1/2 \le r < 1/2`$ and 0 elsewhere. Three kernels are
selected with `setInterpolationStencil()` (`internal/LBMStencils.h` on the Reference platform, and the same formulas
in `platforms/common/src/kernels/lbmCoupling.cc` on the GPU platforms, evaluated in the mixed type):

| Stencil | Nodes | $`\phi(r)`$, with $`s = \lvert r\rvert`$, and 0 elsewhere | Kernel |
|---|---|---|---|
| `Trilinear` | $`2^3`$ | $`1 - s`$ for $`s < 1`$ | cloud-in-cell [27], used in [5] |
| `ThreePoint` | $`3^3`$ | $`\bigl(1 + \sqrt{1 - 3s^2}\bigr)/3`$ for $`s \le 1/2`$, $`\bigl(5 - 3s - \sqrt{1 - 3(1 - s)^2}\bigr)/6`$ for $`1/2 < s < 3/2`$ | Roma, Peskin and Berger [28, 30] |
| `Keys` | $`4^3`$ | $`1 - 5s^2/2 + 3s^3/2`$ for $`s \le 1`$, $`2 - 4s + 5s^2/2 - s^3/2`$ for $`1 < s < 2`$ | cubic convolution with $`a = -1/2`$ [29] |

The same three kernels are the stencils 2, 3 and 4 of the `lb/fluid` fix of LAMMPS [31]; here they are written
from the formulas of the papers. Their properties, along each axis and for every position $`r`$ of the particle
(checked numerically):
- The weights sum to one, $`\sum_j \phi(r - j) = 1`$, and their first moment vanishes,
  $`\sum_j (r - j)\,\phi(r - j) = 0`$: a velocity field linear in space is interpolated exactly, whatever the density
  of the nodes. The second moment $`\sum_j (r - j)^2\phi(r - j)`$ is 0 to 1/4 for the trilinear kernel, 1/4 to 1/3
  for the three-point kernel and zero for Keys, which also interpolates quadratic fields exactly.
- The trilinear kernel and Keys interpolate: $`\phi(0) = 1`$ and $`\phi`$ vanishes at the other integers, so a
  particle at a node sees that node alone, as with the nearest node. The three-point kernel does not
  ($`\phi(0) = 2/3`$). Keys has negative weights, for $`1 < s < 2`$.
- The self weight $`\sum_j \xi_j^2`$, which enters the centred drag and the temperature below, is the product of
  $`\sum_j \phi(r - j)^2`$ over the three axes. It is 1 for the nearest node, goes from 1 at a node to 1/8 at the
  centre of a cell for the trilinear kernel and from 1 to 0.263 for Keys, and is 1/8 wherever the particle is for the
  three-point kernel, whose construction requires $`\sum_j \phi(r - j)^2 = 1/2`$ [28].

**The velocity, not the momentum, is interpolated.** The interpolation weighted with the density,
$`\sum_j \xi_j\rho_j\mathbf u_j/\sum_j \xi_j\rho_j`$, used by LAMMPS [31], interpolates $`\rho\mathbf u`$. Where the
density varies it misses a linear velocity field by the second moment of the kernel times
$`(\partial\rho)(\partial u)/\rho`$, and it is no longer the transpose of the spreading, which the
fluctuation-dissipation balance below requires.

**Momentum and angular momentum.** The weights sum to one, so the nodes receive $`-\mathbf F_k`$ in total: the
fluid nodes of the stencil lose the momentum that the particle gains, apart from the share of its solid nodes, whose
reaction $`-\xi_j\mathbf F_k`$ is transferred to the walls (`getWallForce()`), as with the nearest node. The first
moment of the weights vanishes, so the spread reaction has no torque about the particle,
$`\sum_j \xi_j\,(\mathbf x_j - \mathbf X)\times(-\mathbf F) = 0`$: the coupling exerts no net torque, and the
angular momentum $`\mathbf X\times\mathbf F`$ that the particle gains is the one that the fluid loses. With the
nearest node the reaction acts at a node up to
$`\sqrt3\,\Delta x/2`$ away from the particle.

**Dissipation and fluctuation-dissipation balance.** Because interpolation and spreading use the same weights, the
power of the reaction on the fluid is $`\sum_j (-\xi_j\mathbf F)\cdot\mathbf u_j = -\mathbf F\cdot\mathbf u(\mathbf X)`$:
the drag acts on the relative velocity $`\mathbf w = \mathbf v - \mathbf u(\mathbf X)`$ and dissipates
$`\zeta\lvert\mathbf w\rvert^2`$, with $`\zeta = \gamma m`$. For the velocities $`(\mathbf v, \mathbf u_1, \mathbf u_2,
\dots)`$ of a particle and its nodes, with the masses $`m`$ and $`\rho_j\Delta x^3`$, the friction is
$`-\zeta\,b^{\mathsf T} b`$ with $`b = (1, -\xi_1, -\xi_2, \dots)`$ for each Cartesian component, and the random force
$`\mathbf R`$ on the particle, with $`-\xi_j\mathbf R`$ on the nodes, has the covariance
$`2\zeta k_BT\, b^{\mathsf T} b/\Delta t`$. This is the fluctuation-dissipation balance of Ahlrichs and Dünweg [5],
and it holds for every stencil, every density of the nodes and any number of particles, whether their stencils
overlap or not. In discrete time, in lattice units ($`\Delta t = 1`$, masses in cell masses):
- For one particle and its nodes alone (without streaming and viscosity, as in section 2, Which velocity has the
  right temperature), $`\mathbf w`$ relaxes with the rate $`\lambda = \gamma\,(1 + mK)`$, where
  $`K = \sum_j \xi_j^2/\rho_j`$ is the self weight divided by the density ($`\sum_j \xi_j^2`$ at $`\rho = 1`$): the
  rate $`\gamma\,(1 + m/m_c)`$ of the nearest node with $`m/m_c`$ replaced by $`mK`$. With the explicit drag this
  mode has the temperature $`T/(1 - \lambda/2)`$ (checked to rounding), and its bound of stability, $`\lambda < 2`$,
  is milder than with the nearest node, since $`K \le 1/\rho`$.
- With the centred drag the update of the particle velocities (half steps) and of the node velocities (before and
  after the force) is the midpoint rule of the linear friction. For any symmetric positive semidefinite friction
  matrix $`\Gamma`$ and masses $`M`$, the midpoint rule with this random force maps the canonical distribution of
  the velocities, Gaussian with covariance $`k_BT M^{-1}`$, onto itself: with
  $`\Gamma' = M^{-1/2}\Gamma M^{-1/2}`$ and $`h = 1/2`$ the update is
  $`(1 + h\Gamma')^{-1}(1 - h\Gamma')`$ and the covariance $`k_BT\,(1 + h\Gamma')^{-1}\bigl[(1 - h\Gamma')^2 +
  4h\Gamma'\bigr](1 + h\Gamma')^{-1} = k_BT`$. This holds for every stencil, density and friction, also when the
  stencils of several particles overlap, provided the linear system of the centred drag (below) is solved exactly.
- The collision of the fluctuating fluid (section 7) keeps the same distribution of the node momenta, independent
  of the other moments, and streaming permutes the populations, so with the centred drag the canonical distribution
  of fluid and particles is an exact stationary state of the coupled model, linearized and with the particles at
  fixed positions. Checked in the linearized lattice
  ($`4^3`$ nodes, one particle at a node, at the centre of a cell and at a generic point, two particles with
  overlapping stencils, $`\tau`$ = 0.62 to 3.51, $`m/m_c`$ = 1.33 to 13.3): the stationarity condition holds to
  3e-16 with every stencil, against 2e-3 to 0.2 for the explicit drag. The half-step temperature of the centred
  drag in the fluctuating fluid therefore stays exact with the stencils in this model. The plugin, with the particles
  held at their
  positions on the same lattice, gives the temperatures of the exact stationary state of the linearized model, for
  every stencil, both drags and both fluids, within 0.2%; free particles in the fluctuating fluid have the exact
  half-step temperature within the statistical error.
- The temperatures of section 2 (fluid without fluctuations) and section 7 (explicit drag in the fluctuating fluid)
  come from linear response and hold with $`m/m_c`$ replaced by $`mK`$ and with the self-mobility $`y`$ of the stencil
  (below), for example
  $`T_{\mathrm{explicit}}/T = 1 + \gamma\Delta t\, mK/\bigl(2\,(1 + \zeta y_{\mathrm{explicit}})\bigr)`$ in the
  fluctuating fluid. A particle that moves across the lattice visits every position of a cell alike and sees them
  averaged over the cell; the mean self weight is $`(2/3)^3 = 8/27`$ for the trilinear kernel, 1/8 for the three-point
  kernel and $`(57/70)^3 = 0.540`$ for Keys, the cubes of the means of $`\sum_j \phi(r - j)^2`$ over $`r`$. Averaged in
  this way the formula of the explicit drag in the fluctuating fluid agrees with the measured temperatures within 1%
  (particles of 100 and 1000 Da, against 3% for the nearest node), and those of the fluid without fluctuations are
  approximate, as for the nearest node (`docs/validation.md`, Interpolation stencils). The heating of the explicit
  drag is smaller with the stencils than with the nearest node by about the mean self weight, which the warning on
  the heating uses.

**The centred drag with a stencil.** In the notation of section 2 (Solution of the centred drag, lattice units,
$`h = 1/2`$, $`a = \gamma h`$), with $`\tilde{\mathbf v}_k = \mathbf v_k(t - h) + h\,\mathbf F^{\mathrm c}_k/m_k`$,
$`\tilde{\mathbf u}_j = (\mathbf j_j + h\rho_j\mathbf g)/\rho_j`$ and
$`\tilde{\mathbf U}_k = \sum_j \xi_{jk}\tilde{\mathbf u}_j`$, the drag of particle $`k`$ sees
$`\mathbf v_k(t) = \tilde{\mathbf v}_k + h\,\mathbf F_k/m_k`$ and the nodes
$`\mathbf u_j(t) = \tilde{\mathbf u}_j - h\sum_l \xi_{jl}\mathbf F_l/\rho_j`$, so

```math
(1 + a)\,\mathbf F_k + a\, m_k \sum_l K_{kl}\,\mathbf F_l = -\gamma m_k\,(\tilde{\mathbf v}_k - \tilde{\mathbf U}_k) + \mathbf R_k,
\qquad K_{kl} = \sum_j \frac{\xi_{jk}\,\xi_{jl}}{\rho_j}.
```

- Divided by $`m_k`$, row by row, the matrix is $`(1 + a)/m_k`$ on the diagonal plus $`a K`$, and $`K`$ is positive
  semidefinite (a sum of products of the weights over the nodes): the system is symmetric positive definite and has
  one solution for every friction and time step, the same matrix for the three Cartesian components.
- An isolated particle has
  $`\mathbf F_k = \bigl[-\gamma m_k\,(\tilde{\mathbf v}_k - \tilde{\mathbf U}_k) + \mathbf R_k\bigr]/(1 + a + a\,m_k K_{kk})`$:
  its reaction enters the interpolated velocity with the self weight $`K_{kk}`$, which replaces the $`1/m_c`$ of the
  nearest node.
- With the nearest node $`K_{kl} = 1/\rho_c`$ for the particles of the same node and 0 otherwise, and the solution is
  the closed form of section 2 (checked to rounding).
- Particles whose stencils share nodes are coupled through $`K_{kl}`$ and are solved together, by conjugate
  gradients with the diagonal of the matrix as preconditioner, starting from the solution of the diagonal. The matrix
  is not formed: a product spreads the vector on the nodes and interpolates it back, as the coupling does. The
  iterations stop when the residual of each Cartesian component is 1e-13 of its right-hand side; an isolated particle
  needs none. The forces agree with a solution by Gaussian elimination to 1e-10 (`testCenteredStencilSolve`). On the
  CUDA, OpenCL and HIP platforms the same iterations run on the device: the spread vector is summed per node through
  the segments of the stencils (after each sort of the keys of the particles, one segment per node that a stencil
  reaches, built by scans in a fixed order with the weights and particles of its slots in particle order, so that one
  thread sums each node from contiguous entries; the reactions are summed the same way;
  `docs/architecture.md`), the dot products are reduced in two stages in a
  fixed order (partial sums of a number of work groups that depends only on the number of particles, then one work
  group), so that every rank and every device computes the same sums, and the host reads them to decide when to stop;
  in single precision the iterations stop at 1e-5.

**Self-mobility.** The calculation of section 2 (Self-mobility and relaxation time: linearized collision, unit
force on a periodic lattice of $`16^3`$ nodes) gives, with the force spread by the stencil and the velocity
interpolated by it, $`y_{\mathrm{centred}}\,\eta\,\Delta x`$ below. The explicit drag misses half of the reaction of
the step, $`y_{\mathrm{explicit}} = y_{\mathrm{centred}} - K(\tau - 1/2)/6`$ in units of $`1/(\eta\,\Delta x)`$
(section 2, with the self weight). The plugin gives the same values within 0.0004 with both drags, every kernel,
position and $`\tau`$ (Reference platform, a particle held almost at its place by a small constant force,
`docs/validation.md`, Interpolation stencils).

| Stencil | Position in the cell | $`\sum_j \xi_j^2`$ | centred, $`\tau`$ = 0.62 / 1.1 / 3.51 | explicit, $`\tau`$ = 0.62 / 1.1 / 3.51 |
|---|---|---|---|---|
| nearest node | any | 1 | 0.0815 / 0.1443 / 0.3591 | 0.0615 / 0.0443 / -0.1426 |
| `Trilinear` | node | 1 | 0.0815 / 0.1443 / 0.3591 | 0.0615 / 0.0443 / -0.1426 |
| `Trilinear` | centre | 0.125 | 0.0387 / 0.0470 / 0.0786 | 0.0362 / 0.0345 / 0.0159 |
| `Trilinear` | (0.25, 0.1, 0.4) | 0.267 | 0.0480 / 0.0654 / 0.1279 | 0.0427 / 0.0387 / -0.0058 |
| `ThreePoint` | node | 0.125 | 0.0362 / 0.0445 / 0.0754 | 0.0337 / 0.0320 / 0.0127 |
| `ThreePoint` | centre | 0.125 | 0.0387 / 0.0470 / 0.0786 | 0.0362 / 0.0345 / 0.0159 |
| `ThreePoint` | (0.25, 0.1, 0.4) | 0.125 | 0.0372 / 0.0455 / 0.0766 | 0.0347 / 0.0330 / 0.0139 |
| `Keys` | node | 1 | 0.0815 / 0.1443 / 0.3591 | 0.0615 / 0.0443 / -0.1426 |
| `Keys` | centre | 0.263 | 0.0543 / 0.0715 / 0.1346 | 0.0490 / 0.0452 / 0.0027 |
| `Keys` | (0.25, 0.1, 0.4) | 0.521 | 0.0647 / 0.0975 / 0.2126 | 0.0543 / 0.0454 / -0.0490 |

- With the trilinear kernel and Keys the mobility depends on where the particle is in the cell: at a node they give
  the nearest node, and between a node and the centre of a cell the centred value changes by a factor 2.1 at
  $`\tau = 0.62`$ and 4.6 at $`\tau = 3.51`$ with the trilinear kernel, 1.5 and 2.7 with Keys.
- With the three-point kernel it depends little on the position (within 7%), and the centred value grows by a factor
  2.0 to 2.1 between $`\tau`$ = 0.62 and 3.51, against 4.4 for the nearest node. The growth comes from the term
  $`K(\tau - 1/2)/6`$ of the centred drag: without it, with the explicit drag, $`y`$ decreases from 0.034-0.036 to
  0.013-0.016 and stays positive. The stencil reduces the dependence of the self-mobility on $`\tau`$ (section 2) but does not
  remove it.
- For two particles the same calculation (lattice of $`32^3`$ nodes, approximately corrected for the periodic
  images) gives at
  a distance of six nodes the same mutual mobility for every stencil and the nearest node within 5%, and within 5% of
  the Oseen tensor for $`\tau \le 1.1`$; the stencils change the near field, where the nearest node gives a mobility
  that jumps from cell to cell.

**Open faces and repeated nodes.** Along an axis with open faces (section 1, Open faces) the nodes are $`0 \ldots
n - 1`$, the values imposed by the faces hold one node beyond them, and the particles stay in OpenMM's periodic box of
$`n`$ cells. A stencil must not reach across a face into the fluid of the other side, so along such an axis a node of
the stencil beyond a face is replaced by the last node before it, $`0`$ or $`n - 1`$ (the index is clamped instead of
wrapped), and a particle in the cell between node $`n - 1`$ and the end of the box, $`n - 1 \le X/\Delta x < n`$,
belongs to node $`n - 1`$, also as the owner with the domain decomposition (the nearest node, which does not change,
still gives node 0 for $`X/\Delta x \ge n - 1/2`$). A node that appears in several slots of a stencil along an axis,
the last node near an open face or any node of a periodic axis shorter than the stencil, receives the sum of their
weights in its first slot, and the other slots have weight zero (`LBMStencils::axisWeights()`). The weights still sum to
one and interpolation and spreading still use the same weights, so momentum is conserved and the
fluctuation-dissipation argument above holds, with the weights of the distinct nodes; in particular the self weight
$`\sum_j \xi_j^2`$ in the diagonal of the centred drag is that of the distinct nodes (summed slot by slot, the
diagonal of a repeated node would miss the cross terms of its slots, which would change the preconditioner of the
conjugate gradients but not the solution). What is lost near a face is the first moment: a linear field is no longer interpolated
exactly by a stencil that reaches beyond the face, and the spread reaction has a torque about the particle. With the
trilinear kernel a particle at $`X/\Delta x = n - 1 + f`$ sees node $`n - 1`$ alone, an error of $`f`$ times the
change of the velocity over one cell: in the Couette flow $`u_i = U(i + 1)/(n + 1)`$ between a face at rest and a
face moving with $`U`$ the error is $`fU/(n + 1)`$, up to 5.9% of $`U`$ with $`n = 16`$ (`testStencilOpenFaces`
checks the interpolated velocity near the faces for every kernel). Two other rules were considered and set aside: the
nodes beyond a face holding the value that the face imposes keep linear fields exact at a `Velocity` face, but at a
`Density` face the velocity beyond it depends on the fluid while its share of the reaction would leave the box, so
interpolation and spreading would no longer be transposes; a stencil truncated at the face and renormalized gives
the weights of the rule above with the trilinear kernel, and with the three-point and Keys kernels it loses the first
moment near the face as that rule does, so it keeps no linear field exact either. With
the fluctuating fluid and the centred drag, particles near `Velocity` faces have the set temperature with every
stencil, also in the cell between node $`n - 1`$ and the end of the box; near a `Density` face they are hotter, up to
8% within four nodes, with the nearest node as well, where the fluid alone is hotter too: in its velocity across the
face, and above all in the mean velocity of its planes, up to 4.8 times the temperature along the face on its plane,
as an exact linear model of the boundary step confirms (so `Density` faces are an error with fluid fluctuations,
section 7); near a `DensityVelocity` face at rest the particles keep the set temperature (`docs/validation.md`,
Interpolation stencils, Temperature near open faces).

**Domain decomposition** (section 8). The rank that owns the nearest node of a particle computes
its coupling, as with the nearest node. From the nearest node the stencil reaches one node in each direction with the
trilinear and three-point kernels and two with Keys: before the coupling the ranks exchange the density and the
momentum of the nodes within that distance of their blocks (the coupling halo, after the removal of the fluid
momentum). The coupling forces are summed over the ranks, as with the nearest node, and then every rank adds to its
own nodes the reactions of all the particles, in particle order, so that the sums are those of one domain. With the
centred drag, on the Reference platform the right-hand sides, the diagonal and every product of the conjugate
gradients are summed over the ranks in the same way (one `MPI_Allreduce` of $`3N_p`$ numbers per iteration); on the
GPU platforms the ranks sum once per force evaluation the right-hand sides, the diagonal and the density of every node
that a stencil reaches, from the rank whose block holds it, and then every rank solves the system for all the
particles with the same numbers, without communication during the iterations. In both cases all the ranks run the
same iterations. Without random numbers fluid and particles are identical, bit for bit, to one domain (2 to 8 ranks,
`python/tests/mpi_decomposition.py`). On the GPU platforms the arrays of the block hold as many layers of halo as the
stencil reaches, one, or two with Keys (the populations still stream into the first), and the coupling halo is written
into the halo of the moments, through the host; a node may fill two positions of the halo of a small block. Every rank
computes the weights and sort keys of all the stencils; the keys and the segments hold the bricks and nodes of the
lattice rather than positions in the arrays, so that they are the same on every rank. Along an axis with open faces the owner of a particle is the rank
of the nearest node of the lattice (Open faces, above), whose block and halo hold the whole stencil.

## References

1. J. Latt and B. Chopard, Math. Comput. Simul. 72, 165 (2006): regularized collision.
2. Z. Guo, C. Zheng and B. Shi, Phys. Rev. E 65, 046308 (2002): forcing scheme.
3. M. Lauricella, A. Mukherjee, L. Brandt, S. Succi, D. Izbassarov and A. Montessori, accLB, Procedia Comput. Sci.
   267, 40-51 (2025), doi:10.1016/j.procs.2025.08.231, eq. 6:
   $`f = f^{\mathrm{eq}} + (1 - \omega)\, f^{\mathrm{neq}} + S/2`$, with $`f^{\mathrm{neq}} = f - f^{\mathrm{eq}} + S/2`$
   and its second-order Hermite coefficient in eq. 7.
4. M. Lauricella, A. Montessori, G. Amati, F. Spiga, A. Tiribocchi, M. Bernaschi and S. Succi, LBFAST, Procedia
   Comput. Sci. 286, 34-47 (2026), doi:10.1016/j.procs.2026.08.017, eq. 3, with
   $`f^{\mathrm{neq}} = f - f^{\mathrm{eq}} + S/2`$.
5. P. Ahlrichs and B. Dünweg, J. Chem. Phys. 111, 8225 (1999): frictional particle-fluid coupling.
6. B. Dünweg and A. J. C. Ladd, Adv. Polym. Sci. 221, 89 (2009): review of lattice Boltzmann for soft matter.
7. J. Latt, Choice of units in lattice Boltzmann simulations, LBMethod.org (2008).
8. I. Ginzburg, F. Verhaeghe and D. d'Humières, Commun. Comput. Phys. 3, 427 (2008): two-relaxation-time
   scheme, magic parameter $`\Lambda`$ and exact bounce-back solutions.
9. A. J. C. Ladd, J. Fluid Mech. 271, 285 (1994): Numerical simulations of particulate suspensions via a discretized
   Boltzmann equation. Part 1. Theoretical foundation.
10. A. J. C. Ladd, J. Fluid Mech. 271, 311 (1994): Part 2. Numerical results.
11. T. Krüger, H. Kusumaatmaja, A. Kuzmin, O. Shardt, G. Silva and E. M. Viggen, The Lattice Boltzmann
    Method: Principles and Practice (Springer, 2017).
12. R. D. Groot and P. B. Warren, J. Chem. Phys. 107, 4423 (1997): dissipative particle dynamics, the
    modified velocity-Verlet integrator with $`\lambda`$.
13. A. Brünger, C. L. Brooks III and M. Karplus, Chem. Phys. Lett. 105, 495 (1984): stochastic boundary
    conditions, the midpoint Langevin integrator (BBK).
14. N. Grønbech-Jensen, J. Stat. Phys. 191, 137 (2024): on the definition of velocity in discrete-time,
    stochastic Langevin simulations.
15. N. Grønbech-Jensen, J. Stat. Phys. 193, 12 (2026): linear analysis of stochastic Verlet-type
    integrators for Langevin equations.
16. A. Kassen, V. Shankar and A. L. Fogelson, Int. J. High Perform. Comput. Appl. 36, 443 (2022): a
    fine-grained parallelization of the immersed boundary method.
17. M. Lauricella, A. Montessori, A. Tiribocchi and S. Succi, J. Chem. Phys. 164, 194905 (2026): ghost-mode
    filtered fluctuating lattice Boltzmann method.
18. M. Lulli, L. Biferale, G. Falcucci, M. Sbragaglia, D. Yang and X. Shan, Phys. Rev. E 109, 045304 (2024):
    orthogonal basis of D3Q19.
19. B. Dünweg, U. D. Schiller and A. J. C. Ladd, Phys. Rev. E 76, 036704 (2007): statistical mechanics of the
    fluctuating lattice Boltzmann equation.
20. J. Latt, Hydrodynamic limit of lattice Boltzmann equations, PhD thesis, University of Geneva (2007),
    doi:10.13097/archive-ouverte/unige:464: section 5.2, local regularized boundary condition.
21. J. Latt, B. Chopard, O. Malaspinas, M. Deville and A. Michler, Phys. Rev. E 77, 056703 (2008): straight
    velocity boundaries in the lattice Boltzmann method.
22. O. Malaspinas, Lattice Boltzmann method for the simulation of viscoelastic fluid flows, PhD thesis 4505,
    EPFL (2009): chapter 4, velocity boundary conditions.
23. Q. Zou and X. He, Phys. Fluids 9, 1591 (1997): on pressure and velocity boundary conditions for the lattice
    Boltzmann BGK model.
24. M. Lauricella, A. Tiribocchi, S. Succi, L. Brandt, A. Mukherjee, M. La Rocca and A. Montessori, Phys. Fluids
    37, 072111 (2025), doi:10.1063/5.0271706: thread-safe multiphase lattice Boltzmann model for droplet and
    bubble dynamics at high density and viscosity contrasts; appendix, thread-safe boundary conditions.
25. A. Montessori, M. La Rocca, G. Amati, M. Lauricella, A. Tiribocchi and S. Succi, Phys. Fluids 36, 035171
    (2024): high-order thread-safe lattice Boltzmann model for high performance computing turbulent flow
    simulations.
26. Z. Guo, C. Zheng and B. Shi, Chin. Phys. 11, 366 (2002): non-equilibrium extrapolation method for velocity
    and pressure boundary conditions in the lattice Boltzmann method.
27. C. K. Birdsall and D. Fuss, J. Comput. Phys. 3, 494 (1969), doi:10.1016/0021-9991(69)90058-8: clouds-in-clouds,
    clouds-in-cells physics for many-body plasma simulation (cloud-in-cell weighting).
28. A. M. Roma, C. S. Peskin and M. J. Berger, J. Comput. Phys. 153, 509 (1999), doi:10.1006/jcph.1999.6293: an
    adaptive version of the immersed boundary method (three-point kernel).
29. R. G. Keys, IEEE Trans. Acoust. Speech Signal Process. 29, 1153 (1981), doi:10.1109/TASSP.1981.1163711: cubic
    convolution interpolation for digital image processing.
30. C. S. Peskin, Acta Numer. 11, 479 (2002), doi:10.1017/S0962492902000077: the immersed boundary method.
31. C. Denniston, N. Afrasiabian, M. G. Cole-André, F. E. Mackay, S. T. T. Ollila and T. Whitehead, Comput. Phys.
    Commun. 275, 108318 (2022), doi:10.1016/j.cpc.2022.108318: LAMMPS lb/fluid fix version 2.
32. A. J. C. Ladd and R. Verberg, J. Stat. Phys. 104, 1191 (2001), doi:10.1023/A:1010414013942: lattice-Boltzmann
    simulations of particle-fluid suspensions; section 4.2, collision operator with the kinetic modes at eigenvalue
    -1; section 6.1, slip of bounce-back walls.
