# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""Linear stability of the explicit drag: thresholds of friction*dt from the one-step operator.

The script builds the linear operator of one step of the lattice with coupled particles and computes its spectral
radius as a function of gamma*dt; the threshold is the largest gamma*dt at which the radius does not exceed 1. It
compares the threshold with the stability limit of a closed cell, 2/(1 + K m/m_c), used by the warning of the plugin
(docs/theory.md, section 2, Stability of the explicit drag).

Model, in lattice units (dx = dt = 1, rho_0 = 1, masses in units of the mass of fluid in a cell m_c):
- the fluid is linearized around rest: the populations are deviations from w_i, and the equilibrium keeps the terms
  of order 0 and 1 in the Hermite polynomials, those of order 2 being quadratic in the velocity;
- regularized D3Q19 collision with a single relaxation time tau: the projection of the populations on the Hermite
  polynomials of order 2 is multiplied by 1 - 1/tau, the higher moments are removed;
- Guo forcing, linearized: the node receives the force G in its momentum (the second-order terms of S_i vanish);
- explicit drag, F_k = -gamma m_k (v_k - sum_j xi_kj j_j), with the momentum j_j of node j before the step and the
  stencil weights xi_kj; the node j receives -xi_kj F_k;
- the particles do not move (fixed configuration), feel no other force, and the random forces are left out (they do
  not change the eigenvalues);
- periodic boundaries, and bounce-back at the solid nodes; no regularized walls, no open faces, no removal of the
  fluid momentum.

Within this model the step does not increase the norm sum_nodes c_s^2 sum_i f_i^2/w_i + sum_k m_k v_k^2 as long as
gamma*dt (1 + lambda_max(B)) <= 2, B_kl = sqrt(m_k m_l) sum_j xi_kj xi_lj (docs/theory.md), so the thresholds printed
cannot fall below that limit; the script shows by how much they exceed it.

Usage (numpy only; a few minutes for all the cases, 4^3 nodes, about 0.5 s per eigenvalue computation):

    python devtools/explicit_drag_stability.py            # all the cases of docs/theory.md
    python devtools/explicit_drag_stability.py --measured # only the four cases measured on the Reference platform
    python devtools/explicit_drag_stability.py --nodes 6  # a larger lattice (slower)

Each line prints the case, the threshold of the linear model and the limit of the closed cell. The masses are in Da
with m_c = 602.214 Da/nm^3 x (0.5 nm)^3 = 75.28 Da, the parameters of the measurements of docs/theory.md.
"""

import argparse

import numpy as np

C = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
              [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
              [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1]])
W = np.array([1/3] + [1/18]*6 + [1/36]*12)
CS2 = 1/3
OPPOSITE = [int(np.where((C == -C[i]).all(axis=1))[0][0]) for i in range(19)]
H2 = np.einsum('ia,ib->iab', C, C) - CS2*np.eye(3)[None]

# Per node: projection on the Hermite polynomials of order 0 and 1 (the linearized equilibrium) and on those of
# order 2 (the regularized non-equilibrium part).
P01 = np.outer(W, np.ones(19)) + np.einsum('ia,ka->ik', W[:, None]*C, C)/CS2
P2 = np.einsum('iab,kab->ik', W[:, None, None]*H2, H2)/(2*CS2**2)
# Linearized Guo forcing: the shifted equilibrium and S_i/2 together add w_i c_i.G/c_s^2.
FORCING = W[:, None]*C/CS2

CELL_MASS = 602.214*0.5**3   # Da


def node_index(n, x, y, z):
    return (x % n) + n*((y % n) + n*(z % n))


def step_operator(n, tau, gamma_dt, particles, solid=None):
    """The matrix of one step acting on (populations of the n^3 nodes, velocities of the particles).

    particles: list of (mass in units of m_c, [(node, weight), ...]); solid: boolean array of the solid nodes.
    """
    nodes = n**3
    if solid is None:
        solid = np.zeros(nodes, bool)
    size = 19*nodes + 3*len(particles)
    collision = P01 + (1 - 1/tau)*P2
    post = np.zeros((19*nodes, size))
    for s in range(nodes):
        if not solid[s]:
            post[19*s:19*s+19, 19*s:19*s+19] = collision
    velocities = np.zeros((3*len(particles), size))
    for p, (mass, stencil) in enumerate(particles):
        fluid_velocity = np.zeros((3, size))
        for node, weight in stencil:
            fluid_velocity[:, 19*node:19*node+19] += weight*C.T
        own = np.zeros((3, size))
        own[:, 19*nodes+3*p:19*nodes+3*p+3] = np.eye(3)
        force = -gamma_dt*mass*(own - fluid_velocity)
        velocities[3*p:3*p+3] = own + force/mass
        for node, weight in stencil:
            post[19*node:19*node+19] += FORCING @ (-weight*force)
    streaming = np.zeros((19*nodes, 19*nodes))
    for z in range(n):
        for y in range(n):
            for x in range(n):
                s = node_index(n, x, y, z)
                if solid[s]:
                    continue
                for i in range(19):
                    t = node_index(n, x + C[i, 0], y + C[i, 1], z + C[i, 2])
                    if solid[t]:
                        streaming[19*s + OPPOSITE[i], 19*s + i] = 1.0
                    else:
                        streaming[19*t + i, 19*s + i] = 1.0
    step = np.zeros((size, size))
    step[:19*nodes] = streaming @ post
    step[19*nodes:] = velocities
    return step


def spectral_radius(matrix):
    return np.max(np.abs(np.linalg.eigvals(matrix)))


def threshold(n, tau, particles, solid=None, iterations=16):
    """Bisection on gamma*dt in [0, 2.2] for the largest value with spectral radius <= 1."""
    low, high = 0.0, 2.2
    for _ in range(iterations):
        middle = 0.5*(low + high)
        if spectral_radius(step_operator(n, tau, middle, particles, solid)) > 1 + 1e-9:
            high = middle
        else:
            low = middle
    return 0.5*(low + high)


def closed_cell(mass_da, self_weight=1.0):
    return 2/(1 + self_weight*mass_da/CELL_MASS)


def report(label, value, limit):
    print(f'{label:62s} {value:7.3f} {limit:7.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--nodes', type=int, default=4, help='nodes along each axis (default 4)')
    parser.add_argument('--measured', action='store_true',
                        help='only the four cases measured on the Reference platform')
    args = parser.parse_args()
    n = args.nodes
    print(f'{"case (" + str(n) + "^3 nodes)":62s} {"linear":>7s} {"closed":>7s}')
    for mass, count in ((100, 1), (1000, 1), (130, 3), (130, 4)):
        particles = [(mass/CELL_MASS, [(0, 1.0)])]*count
        report(f'nearest node, tau 0.62, {count} x {mass} Da at one node',
               threshold(n, 0.62, particles), closed_cell(count*mass))
    if args.measured:
        return
    heavy = 1000/CELL_MASS
    for tau in (0.505, 0.55, 1.0, 2.0, 5.0):
        report(f'nearest node, tau {tau}, 1000 Da', threshold(n, tau, [(heavy, [(0, 1.0)])]), closed_cell(1000))
    centre = [(node_index(n, x, y, z), 1/8) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    for tau in (0.62, 1.0):
        report(f'trilinear at the centre of a cell (K = 1/8), tau {tau}, 1000 Da',
               threshold(n, tau, [(heavy, centre)]), closed_cell(1000, 1/8))
    wall = np.zeros(n**3, bool)
    for x in range(n):
        for y in range(n):
            wall[node_index(n, x, y, 0)] = True
    for tau in (0.505, 0.62, 1.0, 2.0):
        report(f'next to a bounce-back wall, tau {tau}, 1000 Da',
               threshold(n, tau, [(heavy, [(node_index(n, 0, 0, 1), 1.0)])], wall), closed_cell(1000))
    channel = wall.copy()
    for x in range(n):
        for y in range(n):
            channel[node_index(n, x, y, 2)] = True
    for tau in (0.505, 0.62, 2.0):
        report(f'channel one node wide, tau {tau}, 1000 Da',
               threshold(n, tau, [(heavy, [(node_index(n, 0, 0, 1), 1.0)])], channel), closed_cell(1000))
    report('two particles of 1000 Da at neighbouring nodes, tau 0.62',
           threshold(n, 0.62, [(heavy, [(0, 1.0)]), (heavy, [(1, 1.0)])]), closed_cell(1000))


if __name__ == '__main__':
    main()
