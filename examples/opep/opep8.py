# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""The OPEP8 coarse-grained model of proteins for OpenMM: one particle per residue.

The folded domains follow OPEPv7, described in

    S. Timr, S. Melchionna, P. Derreumaux, F. Sterpone, "Optimized OPEP force field for simulation of crowded
    protein solutions", J. Phys. Chem. B 127, 3616-3623 (2023), doi:10.1021/acs.jpcb.3c00253,

whose supporting information gives the forms of the nonbonded potentials.  OPEP8 adds the disordered regions,
with their own types of residue and parameters.  The parameters below were provided by F. Sterpone, one of the
authors of OPEP, who gave permission to publish them; this file will cite the article on OPEP8 when it appears.

The model:
- one particle per residue, at the geometric centre of the heavy atoms of the side chain, or at the alpha carbon
  for GLY, ALA and PRO (side_chain_beads());
- a residue inside a folded domain has the OPEPv7 type of its amino acid; outside the folded domains it has the
  type of a disordered region, written with a D in front (DARG, DASP, ...), except GLY, ALA and PRO, which keep
  their type (residue_types());
- elastic network inside each folded domain: harmonic, k = 5 kcal/mol/A^2 = 2092 kJ/mol/nm^2, r0 the distance in
  the reference structure, for every pair of the domain closer than 0.8 nm, consecutive residues included
  (elastic_network());
- bonds between consecutive residues of a chain, unless both lie in the same folded domain: harmonic,
  l0 = 0.38 nm, k = 1000 kJ/mol/nm^2 (chain_bonds()).  Inside a domain the elastic network alone holds the chain,
  so two consecutive residues farther apart than 0.8 nm are not bonded;
- no angles and no dihedrals;
- nonbonded terms, one of three forms for each pair of types, with r in A and energies in kcal/mol:
    12-6   C12/r^12 - C6/r^6, shifted to zero at the cutoff: every pair with a GLY, ALA or PRO;
    opep   eps [(G/r)^6 exp(-2r) + A0 (tanh(2 (r - r0 - 0.5)) - 1)], G = 0.7 (r0 - 0.5) exp(0.4 (r0 - 0.5)),
           A0 = 0.6563701: attractive pairs of side chains;
    opem   eps (r0/r)^8: repulsive pairs of side chains;
  opep and opem are multiplied by the switching function
    S(r) = (rc^2 - r^2)^2 (rc^2 + 2 r^2 - 3 rs^2) / (rc^2 - rs^2)^3
  between rs = 0.9 nm and the cutoff rc = 1.0 nm (the form of CHARMM, B. R. Brooks et al., J. Comput. Chem. 4,
  187-217 (1983)), which acts on the energy, so that the force is its exact derivative.  12-6 has no switch.  The
  cutoff is periodic, and the nonbonded terms are excluded between particles joined by a bond or by the elastic
  network, and only between them (no 1-3 or 1-4 exclusions).

PAIRS gives the OPEPv7 parameters of the 210 pairs of the 20 amino acids: the form, then C12 (kcal/mol A^12) and
C6 (kcal/mol A^6) for 12-6, or r0 (A) and eps (kcal/mol) for opep and opem.  A pair with a disordered type takes
the parameters of its two amino acids, except the 118 pairs of IDR_EPSILON, which have another eps and the same
form and r0.  The masses of the parameter set, MASSES, are in units of kcal/mol fs^2/A^2 = 4.184e-4 Da: 55.04 Da
for GLY, ALA and PRO, 75.07-75.22 Da for the others and 102.14 Da for CYS, not the masses of the residues.

Several proteins.  As in cocomo2.py, a structure may hold several chains, each with its own segment or chain
identifier, and the folded domains of every chain come from a file with one line per chain
(cocomo2.read_domains()).  The elastic network joins only particles of the same domain, and the chain bonds only
consecutive particles of the same chain.

Run as a script, it builds the model of a protein from an all-atom PDB file (--all-atom) or from a PDB file with one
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
import math
import os
import sys

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'cocomo'))
import cocomo2  # noqa: E402  read_beads(), chain_ranges(), read_domains(), centred()

KCAL = 4.184                                    # kJ/mol per kcal/mol
MASS_UNIT = 4.184e-4                            # Da per kcal/mol fs^2/A^2
CALPHA = {'GLY', 'ALA', 'PRO'}                  # one particle at the alpha carbon, no disordered type
BACKBONE = {'N', 'CA', 'C', 'O', 'OXT'}
BOND_LENGTH, BOND_K = 0.38, 1000.0              # nm, kJ/mol/nm^2
ENM_K, ENM_CUTOFF = 5.0*KCAL*100, 0.8           # kJ/mol/nm^2 (5 kcal/mol/A^2), nm
CUTOFF, SWITCH = 1.0, 0.9                       # nm
A0 = 0.6563701

# Masses of the parameter set, in kcal/mol fs^2/A^2 (MASS_UNIT); a disordered type has the mass of its amino acid.
MASSES = {
    'ALA': 131550.0, 'ARG': 179517.0, 'ASN': 179470.0, 'ASP': 179422.0, 'CYS': 244120.0,
    'GLN': 179541.0, 'GLU': 179493.0, 'GLY': 131550.0, 'HIS': 179637.0, 'ILE': 179661.0,
    'LEU': 179613.0, 'LYS': 179470.0, 'MET': 179756.0, 'PHE': 179661.0, 'PRO': 131550.0,
    'SER': 179446.0, 'THR': 179517.0, 'TRP': 179780.0, 'TYR': 179661.0, 'VAL': 179541.0,
}

# OPEPv7 parameters of the pairs of amino acids: form, then C12, C6 (12-6) or r0, eps (opep, opem).
PAIRS = """
ALA  ALA  12-6   53465351.93236  796.97472
ALA  ARG  12-6   44152462.45121  758.02188
ALA  ASN  12-6   14645386.45203  436.56815
ALA  ASP  12-6   12347994.75569  400.86956
ALA  CYS  12-6    7131835.19246  304.65193
ALA  GLN  12-6   21726732.67948  531.74261
ALA  GLU  12-6   20121532.09452  511.72270
ALA  GLY  12-6    2490490.39515  172.00838
ALA  HIS  12-6   21295333.27318  526.43670
ALA  ILE  12-6   21295333.27318  526.43670
ALA  LEU  12-6   18694561.46113  493.24402
ALA  LYS  12-6   27616380.20702  599.49782
ALA  MET  12-6   21295333.27318  526.43670
ALA  PHE  12-6   38388222.12223  706.80961
ALA  PRO  12-6   53465351.93236  796.97472
ALA  SER  12-6    5925421.89209  277.69199
ALA  THR  12-6   11614240.99347  388.77384
ALA  TRP  12-6   68329123.28782  942.98977
ALA  TYR  12-6   42003338.15637  739.34227
ALA  VAL  12-6   17104868.29078  471.80494
ARG  ARG  opem          6.82200    0.30875
ARG  ASN  opem          6.20800    0.04650
ARG  ASP  opep          6.11800    2.43000
ARG  CYS  opem          5.83700    0.72960
ARG  GLN  opep          6.42100    0.37494
ARG  GLU  opep          6.37900    2.51000
ARG  GLY  12-6   14170127.19260  429.42789
ARG  HIS  opem          6.48900    0.09752
ARG  ILE  opem          6.35000    0.42156
ARG  LEU  opem          6.33900    0.15354
ARG  LYS  opem          6.55400    1.22000
ARG  MET  opem          6.41100    0.29784
ARG  PHE  opem          6.74100    0.18736
ARG  PRO  12-6   44152462.45121  758.02188
ARG  SER  opem          5.74500    0.29112
ARG  THR  opem          6.08600    0.01750
ARG  TRP  opep          7.08100    1.17342
ARG  TYR  opep          6.79300    0.94683
ARG  VAL  opem          6.29100    0.30753
ASN  ASN  opep          5.59400    0.10866
ASN  ASP  opep          5.50400    0.39924
ASN  CYS  opem          5.22300    0.66248
ASN  GLN  opep          5.80700    0.18180
ASN  GLU  opep          5.76500    0.03396
ASN  GLY  12-6    4188057.55047  233.45858
ASN  HIS  opem          5.87500    0.17660
ASN  ILE  opem          5.73600    1.32165
ASN  LEU  opem          5.72500    0.81252
ASN  LYS  opep          5.94000    0.36960
ASN  MET  opem          5.79700    0.60608
ASN  PHE  opem          6.12700    0.52113
ASN  PRO  12-6   14645386.45203  436.56815
ASN  SER  opem          5.13100    0.34538
ASN  THR  opem          5.47200    0.02218
ASN  TRP  opep          6.46700    0.29039
ASN  TYR  opem          6.17900    0.02097
ASN  VAL  opem          5.67700    0.96213
ASP  ASP  opem          5.41400    0.64665
ASP  CYS  opem          5.13300    0.75620
ASP  GLN  opem          5.71700    0.21816
ASP  GLU  opem          5.67500    0.68240
ASP  GLY  12-6    3464930.35486  212.34934
ASP  HIS  opep          5.78500    0.60522
ASP  ILE  opem          5.64600    1.20582
ASP  LEU  opem          5.63500    1.33362
ASP  LYS  opep          5.85000    1.86000
ASP  MET  opem          5.70700    1.08500
ASP  PHE  opem          6.03700    1.17648
ASP  PRO  12-6   12347994.75569  400.86956
ASP  SER  opem          5.04100    0.02270
ASP  THR  opem          5.38200    0.01706
ASP  TRP  opem          6.37700    0.11868
ASP  TYR  opep          6.08900    0.25148
ASP  VAL  opem          5.58700    1.45860
CYS  CYS  opep          4.85200    1.43304
CYS  GLN  opem          5.43600    0.07008
CYS  GLU  opem          5.39400    0.86526
CYS  GLY  12-6    1879229.45805  156.38415
CYS  HIS  opep          5.50400    0.70309
CYS  ILE  opep          5.36500    1.73520
CYS  LEU  opep          5.35400    1.45125
CYS  LYS  opem          5.56900    0.84420
CYS  MET  opep          5.42600    1.43304
CYS  PHE  opep          5.75600    1.95331
CYS  PRO  12-6    7131835.19246  304.65193
CYS  SER  opem          4.76000    0.21501
CYS  THR  opem          5.10100    0.01795
CYS  TRP  opep          6.09600    2.24109
CYS  TYR  opep          5.80800    0.47664
CYS  VAL  opep          5.30600    1.68606
GLN  GLN  opem          6.02000    0.24374
GLN  GLU  opem          5.97800    0.24030
GLN  GLY  12-6    6483404.32774  290.47254
GLN  HIS  opem          6.08800    0.39314
GLN  ILE  opem          5.94900    0.24752
GLN  LEU  opem          5.93800    0.17536
GLN  LYS  opep          6.15300    0.59400
GLN  MET  opep          6.01000    0.03441
GLN  PHE  opep          6.34000    0.14004
GLN  PRO  12-6   21726732.67948  531.74261
GLN  SER  opem          5.34400    0.43575
GLN  THR  opem          5.68500    0.02181
GLN  TRP  opep          6.68000    0.36498
GLN  TYR  opep          6.39200    0.47304
GLN  VAL  opem          5.89000    0.33558
GLU  GLU  opem          5.93600    1.04715
GLU  GLY  12-6    5955561.47177  278.39708
GLU  HIS  opep          6.04600    0.36234
GLU  ILE  opem          5.90700    0.93518
GLU  LEU  opem          5.89600    0.64750
GLU  LYS  opep          6.11100    1.92000
GLU  MET  opem          5.96800    0.55560
GLU  PHE  opem          6.29800    0.82620
GLU  PRO  12-6   20121532.09452  511.72270
GLU  SER  opem          5.30200    0.17740
GLU  THR  opem          5.64300    0.02317
GLU  TRP  opep          6.63800    0.54855
GLU  TYR  opep          6.35000    0.49800
GLU  VAL  opem          5.84800    0.96350
GLY  GLY  12-6    5198870.88533  248.52063
GLY  HIS  12-6    6341171.31922  287.26856
GLY  ILE  12-6    6341171.31922  287.26856
GLY  LEU  12-6    5489774.57169  267.28871
GLY  LYS  12-6    8450821.77404  331.62847
GLY  MET  12-6    6341171.31922  287.26856
GLY  PHE  12-6   12149041.91859  397.62458
GLY  PRO  12-6    2490490.39515  172.00838
GLY  SER  12-6    1527406.12705  140.98742
GLY  THR  12-6    3236754.52849  205.23845
GLY  TRP  12-6   22881957.65914  545.69534
GLY  TYR  12-6   13413580.24343  417.80863
GLY  VAL  12-6    4974995.43863  254.44843
HIS  HIS  opep          6.15600    0.96476
HIS  ILE  opem          6.01700    0.33744
HIS  LEU  opem          6.00600    0.17890
HIS  LYS  opem          6.22100    0.57408
HIS  MET  opep          6.07800    0.50745
HIS  PHE  opep          6.40800    0.48621
HIS  PRO  12-6   21295333.27318  526.43670
HIS  SER  opem          5.41200    0.30375
HIS  THR  opem          5.75300    0.02161
HIS  TRP  opep          6.74800    1.54353
HIS  TYR  opep          6.46000    0.70969
HIS  VAL  opem          5.95800    0.44370
ILE  ILE  opep          5.87800    2.16090
ILE  LEU  opep          5.86700    2.92340
ILE  LYS  opem          6.08200    0.41748
ILE  MET  opep          5.93900    1.57320
ILE  PHE  opep          6.26900    2.40533
ILE  PRO  12-6   21295333.27318  526.43670
ILE  SER  opem          5.27300    0.61810
ILE  THR  opem          5.61400    0.02015
ILE  TRP  opep          6.60900    1.67212
ILE  TYR  opep          6.32100    0.98010
ILE  VAL  opep          5.81900    2.39496
LEU  LEU  opep          5.85600    2.99741
LEU  LYS  opem          6.07100    0.37728
LEU  MET  opep          5.92800    2.49390
LEU  PHE  opep          6.25800    2.88639
LEU  PRO  12-6   18694561.46113  493.24402
LEU  SER  opem          5.26200    0.58864
LEU  THR  opem          5.60300    0.02319
LEU  TRP  opep          6.59800    1.81335
LEU  TYR  opep          6.31000    1.21440
LEU  VAL  opep          5.80800    2.33400
LYS  LYS  opem          6.28600    0.88274
LYS  MET  opem          6.14300    0.38500
LYS  PHE  opem          6.47300    0.26686
LYS  PRO  12-6   27616380.20702  599.49782
LYS  SER  opem          5.47700    0.24570
LYS  THR  opem          5.81800    0.02366
LYS  TRP  opep          6.81300    0.99372
LYS  TYR  opep          6.52500    1.24620
LYS  VAL  opem          6.02300    0.27600
MET  MET  opep          6.00000    1.43304
MET  PHE  opep          6.33000    2.92899
MET  PRO  12-6   21295333.27318  526.43670
MET  SER  opem          5.33400    0.58496
MET  THR  opem          5.67500    0.02422
MET  TRP  opep          6.67000    1.43304
MET  TYR  opep          6.38200    1.37930
MET  VAL  opep          5.88000    1.20273
PHE  PHE  opep          6.66000    3.03441
PHE  PRO  12-6   38388222.12223  706.80961
PHE  SER  opem          5.66400    0.18440
PHE  THR  opem          6.00500    0.02467
PHE  TRP  opep          7.00000    2.61495
PHE  TYR  opep          6.71200    1.25391
PHE  VAL  opep          6.21000    2.47934
PRO  PRO  12-6   53465351.93236  796.97472
PRO  SER  12-6    5925421.89209  277.69199
PRO  THR  12-6   11614240.99347  388.77384
PRO  TRP  12-6   68329123.28782  942.98977
PRO  TYR  12-6   42003338.15637  739.34227
PRO  VAL  12-6   17104868.29078  471.80494
SER  SER  opem          4.66800    0.27287
SER  THR  opem          5.00900    0.01820
SER  TRP  opem          6.00400    0.16520
SER  TYR  opem          5.71600    0.15848
SER  VAL  opem          5.21400    0.42650
THR  THR  opem          5.35000    0.02465
THR  TRP  opem          6.34500    0.02389
THR  TYR  opem          6.05700    0.02161
THR  VAL  opem          5.55500    0.01772
TRP  TRP  opep          7.34000    2.27772
TRP  TYR  opep          7.05200    1.74570
TRP  VAL  opep          6.55000    2.27199
TYR  TYR  opep          6.76400    0.95823
TYR  VAL  opep          6.26200    0.99023
VAL  VAL  opep          5.76000    2.15136
"""

# eps (kcal/mol) of the pairs with a disordered type that differ from the pair of their amino acids.
IDR_EPSILON = """
ARG  DASP 1.30000
DARG ASP  1.30000
DARG DASP 1.30000
ARG  DGLU 1.30000
DARG DGLU 1.30000
DARG GLU  1.30000
ARG  DLYS 1.20000
DARG DLYS 1.20000
DARG LYS  1.20000
ASN  DILE 1.20000
DASN DILE 1.20000
DASN ILE  1.20000
ASP  DILE 1.20000
DASP DILE 1.20000
DASP ILE  1.20000
DASP LEU  1.20000
ASP  DLYS 1.30000
DASP DLYS 1.30000
DASP LYS  1.30000
ASP  DVAL 1.20000
DASP DVAL 1.20000
DASP VAL  1.20000
CYS  DCYS 1.20000
DCYS DCYS 1.20000
CYS  DILE 1.20000
DCYS DILE 1.20000
DCYS ILE  1.20000
CYS  DLEU 1.20000
DCYS DLEU 1.20000
DCYS LEU  1.20000
CYS  DMET 1.20000
DCYS DMET 1.20000
CYS  DPHE 1.20000
DCYS DPHE 1.20000
CYS  DTRP 1.20000
DCYS DTRP 1.20000
DCYS TRP  1.20000
CYS  DVAL 1.20000
DCYS DVAL 1.20000
DCYS VAL  1.20000
DGLU DLYS 1.30000
DGLU LYS  1.30000
GLU  DLYS 1.30000
DHIS DTRP 1.20000
DHIS TRP  1.20000
HIS  DTRP 1.20000
DILE DILE 1.20000
ILE  DILE 1.20000
DILE DLEU 1.20000
DILE LEU  1.20000
ILE  DLEU 1.20000
DILE DMET 1.20000
DILE MET  1.20000
ILE  DMET 1.20000
DILE DPHE 1.20000
DILE PHE  1.20000
ILE  DPHE 1.20000
DILE DTRP 1.20000
DILE TRP  1.20000
ILE  DTRP 1.20000
DILE DVAL 1.20000
DILE VAL  1.20000
ILE  DVAL 1.20000
DLEU DLEU 1.20000
LEU  DLEU 1.20000
DLEU DMET 1.20000
DLEU MET  1.20000
LEU  DMET 1.20000
DLEU DPHE 1.20000
DLEU PHE  1.20000
LEU  DPHE 1.20000
DLEU DTRP 1.20000
DLEU TRP  1.20000
LEU  DTRP 1.20000
DLEU DTYR 1.20000
DLEU TYR  1.20000
LEU  DTYR 1.20000
DLEU DVAL 1.20000
DLEU VAL  1.20000
LEU  DVAL 1.20000
DLYS DTYR 1.20000
DLYS TYR  1.20000
LYS  DTYR 1.20000
DMET DMET 1.20000
MET  DMET 1.20000
DMET DPHE 1.20000
DMET PHE  1.20000
MET  DPHE 1.20000
DMET DTRP 1.20000
DMET TRP  1.20000
MET  DTRP 1.20000
DMET DTYR 1.20000
DMET TYR  1.20000
MET  DTYR 1.20000
DMET DVAL 1.20000
DMET VAL  1.20000
MET  DVAL 1.20000
DPHE DPHE 1.20000
PHE  DPHE 1.20000
DPHE DTRP 1.20000
DPHE TRP  1.20000
PHE  DTRP 1.20000
DPHE DTYR 1.20000
DPHE TYR  1.20000
PHE  DTYR 1.20000
DPHE DVAL 1.20000
DPHE VAL  1.20000
PHE  DVAL 1.20000
DTRP DTRP 1.20000
TRP  DTRP 1.20000
DTRP DTYR 1.20000
DTRP TYR  1.20000
TRP  DTYR 1.20000
DTRP DVAL 1.20000
DTRP VAL  1.20000
TRP  DVAL 1.20000
DVAL DVAL 1.20000
VAL  DVAL 1.20000
"""


def _tables():
    pairs = {}
    for line in PAIRS.strip().splitlines():
        a, b, form, x, y = line.split()
        pairs[a, b] = pairs[b, a] = (form, float(x), float(y))
    idr = {}
    for line in IDR_EPSILON.strip().splitlines():
        a, b, eps = line.split()
        idr[a, b] = idr[b, a] = float(eps)
    return pairs, idr


_PAIRS, _IDR_EPSILON = _tables()
TYPES = sorted(MASSES) + sorted('D' + name for name in MASSES if name not in CALPHA)


def amino_acid(kind):
    """The amino acid of a type: ARG for ARG and DARG."""
    return kind[1:] if len(kind) == 4 and kind[0] == 'D' else kind


def pair_parameters(a, b):
    """The form ('12-6', 'opep' or 'opem') and the two parameters of the pair of types a and b."""
    form, x, y = _PAIRS[amino_acid(a), amino_acid(b)]
    return form, x, _IDR_EPSILON.get((a, b), y)


def side_chain_beads(path):
    """Read an all-atom PDB file and place one particle per residue: at the geometric centre of the heavy atoms of
    the side chain (all but N, CA, C, O and OXT), or at the alpha carbon for GLY, ALA and PRO.

    Returns the residue names, the chain of each particle and the positions in nm (an N x 3 array), as
    cocomo2.read_beads().  Only the ATOM records of the first model are read, hydrogens are skipped and so are
    alternate locations other than the first ("A" or blank).  The chain is the segment identifier (columns 73-76) if
    present, otherwise the chain identifier (column 22).  A residue without the atoms that it needs is an error;
    missing residues are not detected, and the particles on the two sides of a gap would be bonded."""
    residues = {}
    with open(path) as pdb:
        for line in pdb:
            if line.startswith('ENDMDL'):
                break
            if not line.startswith('ATOM') or line[16] not in ' A':
                continue
            atom = line[12:16].strip()
            element = line[76:78].strip() or atom.lstrip('0123456789')[:1]
            if element.upper() in ('H', 'D'):
                continue
            key = (line[72:76].strip() or line[21], line[22:27])
            name = line[17:20].strip()
            residue = residues.setdefault(key, (name, {}))
            residue[1][atom] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    names, chains, positions = [], [], []
    for (chain, number), (name, atoms) in residues.items():
        if name not in MASSES:
            raise ValueError('%s: residue %s %s of chain %s is not one of the 20 amino acids' % (
                path, name, number.strip(), chain))
        if name in CALPHA:
            if 'CA' not in atoms:
                raise ValueError('%s: residue %s %s of chain %s has no CA' % (path, name, number.strip(), chain))
            position = atoms['CA']
        else:
            side = [xyz for atom, xyz in atoms.items() if atom not in BACKBONE]
            if not side:
                raise ValueError('%s: residue %s %s of chain %s has no side-chain atom' % (
                    path, name, number.strip(), chain))
            position = np.mean(side, axis=0)
        names.append(name)
        chains.append(chain)
        positions.append(position)
    return names, chains, 0.1*np.array(positions)


def write_beads(path, names, chains, positions, box=None):
    """Write the particles to a PDB file that cocomo2.read_beads() reads: one ATOM record per residue, named CA,
    with the position in A and the chain as chain identifier (its first character) and segment identifier."""
    with open(path, 'w') as pdb:
        if box:
            pdb.write('CRYST1%9.3f%9.3f%9.3f  90.00  90.00  90.00 P 1           1\n' % (10*box, 10*box, 10*box))
        number = 0
        for i, (name, chain, xyz) in enumerate(zip(names, chains, 10*np.asarray(positions))):
            number = 1 if i == 0 or chain != chains[i - 1] else number + 1
            pdb.write('ATOM  %5d  CA  %3s %1s%4d    %8.3f%8.3f%8.3f  1.00  0.00      %-4s C\n' % (
                (i + 1) % 100000, name, chain[:1], number % 10000, xyz[0], xyz[1], xyz[2], chain[:4]))
        pdb.write('END\n')


def residue_types(names, domains):
    """The type of every residue: its amino acid inside a folded domain, the disordered type (D in front) outside,
    except GLY, ALA and PRO.  domains is a list of (first, last) residue numbers, counted from 1, both included."""
    folded = set()
    for first, last in domains:
        folded.update(range(first - 1, last))
    return [name if i in folded or name in CALPHA else 'D' + name for i, name in enumerate(names)]


def chain_bonds(chains, domains):
    """Pairs (i, j) of consecutive particles of the same chain that do not both lie in the same folded domain.
    domains as in residue_types()."""
    domain = {}
    for k, (first, last) in enumerate(domains):
        for i in range(first - 1, last):
            domain[i] = k
    return [(i, i + 1) for i in range(len(chains) - 1)
            if chains[i] == chains[i + 1] and (i not in domain or domain[i] != domain.get(i + 1))]


def elastic_network(positions, domains, cutoff=ENM_CUTOFF):
    """Pairs (i, j, r0) of the elastic network: particles of the same domain closer than cutoff (nm) in the
    reference positions, consecutive ones included.  domains as in residue_types()."""
    positions = np.asarray(positions)
    pairs = []
    for first, last in domains:
        x = positions[first - 1:last]
        distance = np.sqrt(((x[:, None, :] - x[None, :, :])**2).sum(axis=-1))
        for i, j in zip(*np.nonzero(np.triu(distance <= cutoff, 1))):
            pairs.append((first - 1 + int(i), first - 1 + int(j), float(distance[i, j])))
    return pairs


def nonbonded_force(types, cutoff=CUTOFF, switch=SWITCH):
    """The CustomNonbondedForce of the 12-6, opep and opem terms for particles of the given types, with a periodic
    cutoff (nm) and the switching function of opep and opem from switch (nm) to the cutoff (None: no switch).  The
    expression works in A and kcal/mol and converts the energy to kJ/mol."""
    present = sorted(set(types), key=TYPES.index)
    n = len(present)
    tables = {name: np.zeros((n, n)) for name in ('C12', 'C6', 'R0', 'EPS', 'G6', 'OP')}
    tables['R0'][:] = 1.0
    for i, a in enumerate(present):
        for j, b in enumerate(present):
            form, x, y = pair_parameters(a, b)
            if form == '12-6':
                tables['C12'][i, j], tables['C6'][i, j] = x, y
            else:
                tables['R0'][i, j], tables['EPS'][i, j] = x, y
                if form == 'opep':
                    tables['OP'][i, j] = 1.0
                    tables['G6'][i, j] = (0.7*(x - 0.5)*math.exp(0.4*(x - 0.5)))**6
    rc = 10*cutoff
    if switch is None:
        s = '1'
    else:
        s = 'select(step(r - %r), (%r - r^2)^2*(%r + 2*r^2 - %r)/%r, 1)' % (
            switch, cutoff**2, cutoff**2, 3*switch**2, (cutoff**2 - switch**2)**3)
    expression = ('%r*(C12(t1, t2)/ra^12 - C6(t1, t2)/ra^6 - C12(t1, t2)/%r + C6(t1, t2)/%r'
                  ' + s*EPS(t1, t2)*(OP(t1, t2)*(G6(t1, t2)/ra^6*exp(-2*ra) + %r*(tanh(2*(ra - R0(t1, t2) - 0.5)) - 1))'
                  ' + (1 - OP(t1, t2))*(R0(t1, t2)/ra)^8));'
                  ' s = %s; ra = 10*r; t1 = type1; t2 = type2' % (KCAL, rc**12, rc**6, A0, s))
    force = mm.CustomNonbondedForce(expression)
    for name, table in tables.items():
        force.addTabulatedFunction(name, mm.Discrete2DFunction(n, n, table.T.flatten().tolist()))
    force.addPerParticleParameter('type')
    for kind in types:
        force.addParticle([float(present.index(kind))])
    force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    force.setCutoffDistance(cutoff)
    return force


def create_system(types, box, bonds=(), enm_pairs=(), cutoff=CUTOFF, switch=SWITCH):
    """An OpenMM System with the OPEP8 model, in a cubic periodic box of side box (nm).

    types come from residue_types(), bonds from chain_bonds(), enm_pairs from elastic_network().  The forces are in
    groups 0 (chain bonds), 1 (elastic network) and 2 (nonbonded terms, nonbonded_force()).
    """
    unknown = sorted(set(types) - set(TYPES))
    if unknown:
        raise ValueError('types not in OPEP8: %s' % ', '.join(unknown))
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
    for kind in types:
        system.addParticle(MASSES[amino_acid(kind)]*MASS_UNIT)
    bonded = set()
    chain = mm.HarmonicBondForce()
    for i, j in bonds:
        chain.addBond(i, j, BOND_LENGTH, BOND_K)
        bonded.add((min(i, j), max(i, j)))
    network = mm.HarmonicBondForce()
    for i, j, r0 in enm_pairs:
        network.addBond(i, j, r0, ENM_K)
        bonded.add((min(i, j), max(i, j)))
    nonbonded = nonbonded_force(types, cutoff, switch)
    for i, j in sorted(bonded):
        nonbonded.addExclusion(i, j)
    for group, force in enumerate((chain, network, nonbonded)):
        force.setForceGroup(group)
        system.addForce(force)
    return system


def energies(context):
    """Potential energy (kJ/mol) of the chain bonds, the elastic network and the nonbonded terms."""
    return [context.getState(getEnergy=True, groups={group}).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole) for group in range(3)]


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
                         help='folded domains of every chain, one line per chain (cocomo2.read_domains())')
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
        names, chains, positions = side_chain_beads(args.all_atom)
    else:
        names, chains, positions = cocomo2.read_beads(args.pdb)
    positions = cocomo2.centred(positions, args.box)
    if args.write_beads:
        write_beads(args.write_beads, names, chains, positions, args.box)
    domains = cocomo2.read_domains(args.domains, chains) if args.domains else (
        [tuple(args.domain)] if args.domain else [])
    types = residue_types(names, domains)
    bonds = chain_bonds(chains, domains)
    pairs = elastic_network(positions, domains)
    system = create_system(types, args.box, bonds, pairs)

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
        args.all_atom or args.pdb, len(types), len(cocomo2.chain_ranges(chains)),
        '' if len(cocomo2.chain_ranges(chains)) == 1 else 's', describe(domains), disordered))
    print('%d chain bonds, %d elastic bonds; platform %s; box %g nm, %d^3 nodes' % (
        len(bonds), len(pairs), simulation.context.getPlatform().getName(), args.box, nodes))
    dx, dt, tau = force.getLatticeParametersInContext(simulation.context)
    print('Lattice: dx %g nm, dt %g ps, tau %.4f; fluid density %g kg/m^3; %s stencil; %s drag%s' % (
        dx.value_in_unit(unit.nanometer), dt.value_in_unit(unit.picosecond), tau, args.density, args.stencil,
        args.drag.lower(), ', fluctuating fluid' if args.fluid_fluctuations else ''))
    print('Energy (kJ/mol) of the chain bonds, elastic network, nonbonded terms: %.1f %.1f %.1f'
          % tuple(energies(simulation.context)))
    simulation.minimizeEnergy(tolerance=100*unit.kilojoule_per_mole/unit.nanometer, maxIterations=500000)
    print('After the minimization:                                               %.1f %.1f %.1f'
          % tuple(energies(simulation.context)))
    simulation.context.setVelocitiesToTemperature(args.temperature, args.seed)
    simulation.reporters.append(app.StateDataReporter(sys.stdout, args.report, step=True, potentialEnergy=True,
                                                      temperature=True, speed=True))
    if args.dcd:
        simulation.reporters.append(app.DCDReporter(args.dcd, args.report))
    simulation.step(args.steps)


if __name__ == '__main__':
    main()
