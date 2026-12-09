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
identifier, and the folded domains of every chain come from a file with one line per chain (read_domains()).  The
elastic network joins only particles of the same domain, and the chain bonds only consecutive particles of the same
chain.

Reference structure.  The elastic network takes its distances from a reference structure of the folded domains: by
default the structure itself.  As in cocomo2.py, read_reference() takes another one, all-atom, places the particles in
it as side_chain_beads() does, and stops unless it holds the residues of the structure one by one and is complete
(check_reference()) and unless every domain lies inside one chain (check_domains()).  The starting positions and the
reference are then independent: a structure taken from a run of COCOMO2, with its particles at the alpha carbons,
keeps the native geometry of its folded domains in OPEP8.  domain_rmsd() measures how far the starting structure is
from the reference.

Restraints.  Some particles can be held near their starting positions by harmonic springs, for example those that
tie a protein to a membrane (docs/user_guide/api_reference.md, "Particles held in place").  They are not part of the
model: restrained_particles() reads the particles to hold, restraint_force() builds the springs, and create_system()
adds them when it is given particles to hold.

The driver that runs the model in a lattice Boltzmann fluid is main.py, in this directory.
"""

import math
import sys

import numpy as np
import openmm as mm
import openmm.unit as unit

MODEL = 'OPEP8'
MAPPING = 'side-chain centres (alpha carbons for GLY, ALA and PRO)'   # in the REMARK of write_beads()
BEADS_REMARK = 'openmm-lbm beads:'

KCAL = 4.184                                    # kJ/mol per kcal/mol
MASS_UNIT = 4.184e-4                            # Da per kcal/mol fs^2/A^2
CALPHA = {'GLY', 'ALA', 'PRO'}                  # one particle at the alpha carbon, no disordered type
BACKBONE = {'N', 'CA', 'C', 'O', 'OXT', 'OT1', 'OT2', 'OC1', 'OC2'}   # with the C-terminal oxygens of CHARMM, GROMACS
# The heavy atoms of every amino acid in a protein chain, by their names in the PDB, which a residue of a reference
# structure must have (check_reference()).  Names after "/" are other names of the same atom: the first oxygen of the
# C-terminal residue, OT1 in CHARMM and OC1 in GROMACS, and CD1 of ILE, CD in CHARMM.  The second oxygen of the
# C-terminal residue, OXT, OT2 in CHARMM, OC2 in GROMACS, may be added (TERMINAL_OXYGENS).
HEAVY_ATOMS = {name: ('N', 'CA', 'C', 'O/OT1/OC1') + tuple(side.split()) for name, side in {
    'ALA': 'CB', 'ARG': 'CB CG CD NE CZ NH1 NH2', 'ASN': 'CB CG OD1 ND2', 'ASP': 'CB CG OD1 OD2', 'CYS': 'CB SG',
    'GLN': 'CB CG CD OE1 NE2', 'GLU': 'CB CG CD OE1 OE2', 'GLY': '', 'HIS': 'CB CG ND1 CD2 CE1 NE2',
    'ILE': 'CB CG1 CG2 CD1/CD', 'LEU': 'CB CG CD1 CD2', 'LYS': 'CB CG CD CE NZ', 'MET': 'CB CG SD CE',
    'PHE': 'CB CG CD1 CD2 CE1 CE2 CZ', 'PRO': 'CB CG CD', 'SER': 'CB OG', 'THR': 'CB OG1 CG2',
    'TRP': 'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2', 'TYR': 'CB CG CD1 CD2 CE1 CE2 CZ OH', 'VAL': 'CB CG1 CG2'}.items()}
TERMINAL_OXYGENS = ('OXT', 'OT2', 'OC2')
BOND_LENGTH, BOND_K = 0.38, 1000.0              # nm, kJ/mol/nm^2
ENM_K, ENM_CUTOFF = 5.0*KCAL*100, 0.8           # kJ/mol/nm^2 (5 kcal/mol/A^2), nm
CUTOFF, SWITCH = 1.0, 0.9                       # nm
A0 = 0.6563701
RESTRAINT_K = 1000.0                            # kJ/mol/nm^2, the restraints (not part of the model)
RESTRAINT_GROUP = 4                             # force group of the restraints; main.py puts the LBMForce in 3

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


# Structure: the same functions as in cocomo2.py, copied so that this file stands alone (a test in
# python/tests/TestExamples.py checks that the copies give the same results).


def read_beads(path):
    """Read a coarse-grained PDB file with one bead per residue.

    Returns the residue names, the chain of each bead and the positions in nm (an N x 3 array).  The
    chain is the segment identifier (columns 73-76) if present, otherwise the chain identifier
    (column 22); consecutive beads of the same chain are bonded.  The file may come from anywhere: the
    position of each record is taken as it is, whatever the name of its atom.  check_one_per_residue() stops at
    a file with several records for a residue, as an all-atom file (side_chain_beads() reads those), and
    warn_mapping() warns about a file that write_beads() of the other model wrote.
    """
    names, chains, numbers, positions, remark = [], [], [], [], None
    with open(path) as pdb:
        for line in pdb:
            if line.startswith('REMARK') and BEADS_REMARK in line:
                remark = line.split(BEADS_REMARK, 1)[1].strip()
            if not line.startswith(('ATOM', 'HETATM')):
                continue
            names.append(line[17:20].strip())
            chains.append(line[72:76].strip() or line[21])
            numbers.append(line[22:27])
            positions.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    check_one_per_residue(path, names, chains, numbers)
    unknown = sorted(set(names) - set(MASSES))
    if unknown:
        raise ValueError('residues not among the 20 amino acids of OPEP8: %s' % ', '.join(unknown))
    warn_mapping(path, remark)
    return names, chains, 0.1*np.array(positions)


def check_one_per_residue(path, names, chains, numbers):
    """Stop at a PDB file that is not one particle per residue.  numbers are the residue number and insertion code
    of every record (columns 23-27).  Two records one after the other with the same chain and number are two atoms
    of one residue: an all-atom file.  A number that comes back after other residues of its chain means two chains
    with the same identifier one after the other, which would be read as one chain.  Records without a residue
    number are not checked."""
    seen = set()
    for i, (chain, number) in enumerate(zip(chains, numbers)):
        if i > 0 and chain != chains[i - 1]:
            seen = set()                        # a new chain: the numbers may start again
        if not number[:4].strip():
            continue
        where = '%s: residue %s %s of chain %s' % (path, names[i], number.strip(), chain)
        if i > 0 and chain == chains[i - 1] and number == numbers[i - 1]:
            raise ValueError('%s has more than one record: this file is not one particle per residue (an all-atom '
                             'file? the scripts read it with --all-atom)' % where)
        if number in seen:
            raise ValueError('%s comes back after other residues of the chain: two chains with the same identifier '
                             'one after the other? Give each chain its own segment or chain identifier' % where)
        seen.add(number)


def warn_mapping(path, remark):
    """A warning when the file was written by write_beads() of another model (remark, the text after BEADS_REMARK):
    its particles sit elsewhere in the residues, and they are used as they are."""
    if remark and remark.split(',')[0] != MODEL:
        print('Warning: %s holds the beads of %s; in %s they sit at the %s, and these positions are used as they '
              'are' % (path, remark, MODEL, MAPPING), file=sys.stderr)


def chain_ranges(chains):
    """The chains of a structure, in the order of the file, as (start, end) bead indices counted from 0, end
    excluded: a chain is a run of consecutive beads with the same chain identifier (read_beads()).  Two proteins
    that follow each other with the same identifier form one chain, bonded at the junction: give every protein its
    own identifier."""
    ranges = []
    for i in range(len(chains)):
        if i == 0 or chains[i] != chains[i - 1]:
            ranges.append([i, i + 1])
        else:
            ranges[-1][1] = i + 1
    return [tuple(r) for r in ranges]


def read_domains(path, chains):
    """The folded domains of every chain, from a text file with one line per chain, in the order of the chains in
    the structure (chain_ranges()), returned as a list of (first, last) in the numbering of the whole structure,
    counted from 1, both included, as exposure() and elastic_network() take them.

    On each line, the domains of the chain as pairs FIRST LAST separated by commas, in residue numbers counted from
    1 inside the chain (the position of the bead in its chain, not the residue number of the PDB file), both
    included, in increasing order and without overlaps; a line with only "-" is a chain without folded domain (a
    disordered protein: no exposure scaling and no elastic network).  Text after "#" is a comment; empty lines are
    skipped.  For example, for three chains of 100, 150 and 200 beads,

        10 12, 20 23     # chain 1: two domains
        2 10             # chain 2: one domain
        -                # chain 3: disordered

    gives [(10, 12), (20, 23), (102, 110)].  The file must have exactly one line per chain, and every domain must
    lie inside its chain; an error says where it does not."""
    ranges = chain_ranges(chains)
    lines = []
    with open(path) as text:
        for number, line in enumerate(text, start=1):
            line = line.split('#', 1)[0].strip()
            if line:
                lines.append((number, line))
    if len(lines) != len(ranges):
        raise ValueError('%s has %d lines with domains and the structure %d chains: give one line per chain, in the '
                         'order of the chains, and "-" for a chain without folded domain' % (
                             path, len(lines), len(ranges)))
    domains = []
    for (number, line), (start, end), chain in zip(lines, ranges, (chains[r[0]] for r in ranges)):
        if line == '-':
            continue
        previous = 0
        for pair in line.split(','):
            values = pair.split()
            if len(values) != 2 or not all(value.isdigit() for value in values):
                raise ValueError('%s, line %d: expected pairs of whole numbers FIRST LAST separated by commas, or "-", '
                                 'got %r' % (path, number, pair.strip()))
            first, last = int(values[0]), int(values[1])
            if not 1 <= first <= last <= end - start:
                raise ValueError('%s, line %d: the domain %d %d is not inside chain %s, which has %d residues' % (
                    path, number, first, last, chain, end - start))
            if first <= previous:
                raise ValueError('%s, line %d: the domain %d %d overlaps or precedes the one before it, which ends '
                                 'at %d' % (path, number, first, last, previous))
            previous = last
            domains.append((start + first, start + last))
    return domains


def centred(positions, box):
    """The positions translated so that their mean is at the centre of the box (box_sides())."""
    return positions - positions.mean(axis=0) + 0.5*box_sides(box)


def box_sides(box):
    """The three sides (nm) of a rectangular periodic box, as an array: box is one number, the side of a cubic box,
    or three, the sides along x, y and z.  Every side must be finite and positive."""
    if box is None:
        raise ValueError('the box is not given')
    sides = np.asarray(box, dtype=float).reshape(-1)
    if sides.size == 1:
        sides = np.repeat(sides, 3)
    if sides.size != 3:
        raise ValueError('the box takes one side (a cubic box) or three sides (x y z), not %d values' % sides.size)
    if not np.all(np.isfinite(sides)) or np.any(sides <= 0):
        raise ValueError('the sides of the box must be finite and positive, not %s nm'
                         % ' '.join('%g' % side for side in sides))
    return sides


def lattice_nodes(box, spacing):
    """The nodes along x, y and z of the lattice of cubic cells of side spacing (nm) that fills the box (box_sides()).
    Each side must be a whole number of spacings, within a relative 1e-9, and is checked alone; it is never changed to
    become one: the error names the side and the two nearest valid sides."""
    nodes = []
    for axis, side in zip('xyz', box_sides(box)):
        n = round(side/spacing)
        if n < 1 or abs(n*spacing - side) > 1e-9*side:
            below = max(math.floor(side/spacing), 1)
            raise ValueError('the side of the box along %s, %g nm, is not a whole number of lattice spacings of %g nm: '
                             'the nearest valid sides are %g and %g nm'
                             % (axis, side, spacing, below*spacing, (below + 1)*spacing))
        nodes.append(n)
    return nodes


def box_vectors(box):
    """The three periodic box vectors (nm) of the rectangular box (box_sides())."""
    a, b, c = box_sides(box)
    return mm.Vec3(a, 0, 0), mm.Vec3(0, b, 0), mm.Vec3(0, 0, c)


def box_text(box, form='%g'):
    """The box in a printed summary: '20 nm' for a cubic box, as the scripts printed it before the rectangular boxes,
    '20 x 20 x 40 nm' otherwise; form formats each side."""
    sides = box_sides(box)
    if sides[0] == sides[1] == sides[2]:
        return (form + ' nm') % sides[0]
    return ' x '.join(form % side for side in sides) + ' nm'


def grid_text(nodes):
    """The lattice in a printed summary: '40^3' for a cubic one, '40 x 40 x 80' otherwise."""
    if nodes[0] == nodes[1] == nodes[2]:
        return '%d^3' % nodes[0]
    return '%d x %d x %d' % tuple(nodes)


def periodic_image_warnings(positions, chains, box, cutoff):
    """Warnings, as text, for the chains of the starting structure that may interact with their own periodic images: a
    prudent check, not a proof that they do.  A chain is reported when its extent along an axis plus the cutoff (nm)
    exceeds the side of the box along that axis; otherwise when its size plus the cutoff exceeds the shortest side,
    because the extent along an axis changes as the chain rotates.  The size is twice the largest distance of a
    particle from the centre of the chain, an upper bound of its extent along any direction.  A chain that meets the
    images of other chains is not reported: that is the periodic system."""
    sides = box_sides(box)
    positions = np.asarray(positions, dtype=float)
    warnings = []
    for start, end in chain_ranges(chains):
        x = positions[start:end]
        extent = x.max(axis=0) - x.min(axis=0)
        size = 2*np.sqrt(((x - x.mean(axis=0))**2).sum(axis=1).max())
        axes = [axis for axis in range(3) if extent[axis] + cutoff > sides[axis]]
        if axes:
            warnings.append('chain %s extends %s nm along %s: with the cutoff of %g nm it may interact with its own '
                            'periodic image (box %s)' % (
                                chains[start], ', '.join('%.1f' % extent[axis] for axis in axes),
                                ', '.join('xyz'[axis] for axis in axes), cutoff, box_text(sides)))
        elif size + cutoff > sides.min():
            warnings.append('chain %s is up to %.1f nm across: with the cutoff of %g nm it may interact with its own '
                            'periodic image if it rotates (box %s)' % (chains[start], size, cutoff, box_text(sides)))
    return warnings


# Restraints, not part of the model: the same functions as in cocomo2.py, copied as those above (the test checks
# them too).  create_system() puts the restraints in force group RESTRAINT_GROUP.


def restrained_particles(numbers=(), path=None, count=0):
    """The particles to restrain, counted from 0 and sorted, from their numbers counted from 1 in the whole
    structure of count particles: those of numbers and those of the file path (numbers separated by spaces or new
    lines; text after "#" is a comment).  A number outside 1..count, or given twice, is an error."""
    numbers = list(numbers)
    if path:
        with open(path) as lines:
            for k, line in enumerate(lines):
                for word in line.split('#')[0].split():
                    try:
                        numbers.append(int(word))
                    except ValueError:
                        raise ValueError('%s, line %d: %r is not a particle number' % (path, k + 1, word)) from None
    repeated = sorted({n for n in numbers if numbers.count(n) > 1})
    if repeated:
        raise ValueError('particles restrained more than once: %s' % ' '.join(map(str, repeated)))
    outside = sorted(n for n in numbers if not 1 <= n <= count)
    if outside:
        raise ValueError('particles to restrain outside the structure of %d particles (numbered from 1): %s'
                         % (count, ' '.join(map(str, outside))))
    return sorted(n - 1 for n in numbers)


def restraint_force(indices, positions, k=RESTRAINT_K):
    """Harmonic restraints that hold the particles of indices (counted from 0) near their anchors, their rows of
    positions (nm): energy k d^2/2, with k in kJ/mol/nm^2 and d the distance from the anchor in the periodic box
    (periodicdistance), so that a particle that crosses a face of the box is pulled back to its anchor and not to
    the image on the other side.  At temperature T a particle stays about sqrt(kB T/k) from its anchor along each
    axis: 0.051 nm at 310 K with the default k."""
    if not k > 0:
        raise ValueError('the force constant of the restraints must be positive')
    force = mm.CustomExternalForce('0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2')
    for name in ('k', 'x0', 'y0', 'z0'):
        force.addPerParticleParameter(name)
    for i in indices:
        force.addParticle(int(i), [float(k)] + [float(c) for c in positions[i]])
    return force


def restraint_summary(restrained, k):
    """One line on the restraints: the number of particles, the numbers (from 1) of the first ten, and k."""
    numbers = ' '.join(str(i + 1) for i in restrained[:10]) + (' ...' if len(restrained) > 10 else '')
    return 'Restraints: %d particle%s (%s) held at their starting positions, k %g kJ/mol/nm^2' % (
        len(restrained), '' if len(restrained) == 1 else 's', numbers, k)


def side_chain_beads(path):
    """Read an all-atom PDB file and place one particle per residue: at the geometric centre of the heavy atoms of
    the side chain (all but N, CA, C, O and the C-terminal oxygens, OXT, or OT1 and OT2 in CHARMM, OC1 and OC2 in
    GROMACS: BACKBONE), or at the alpha carbon for GLY, ALA and PRO.

    Returns the residue names, the chain of each particle and the positions in nm (an N x 3 array), as
    read_beads().  The residues are those of read_residues(): only the ATOM records of the first model, without
    hydrogens, with the first alternate location ("A" or blank); the chain is the segment identifier (columns 73-76)
    if present, otherwise the chain identifier (column 22).  A residue without the atoms that it needs is an error,
    and so is a residue whose records come back after those of other residues (two chains with the same identifier
    one after the other); missing residues are not detected, and the particles on the two sides of a gap would be
    bonded."""
    return map_residues(path, read_residues(path))


def read_residues(path):
    """The residues of an all-atom PDB file, in the order of the file, as (chain, number, name, atoms): the chain is
    the segment identifier (columns 73-76) if present, otherwise the chain identifier (column 22); number is the
    residue number and insertion code (columns 23-27); atoms maps the name of every heavy atom to its element and its
    position in A.  Only the ATOM records of the first model are read; hydrogens are skipped (element H or D, from
    columns 77-78 or else from the first letter of the atom name), and so are alternate locations other than the
    first ("A" or blank).  A residue whose records come back after those of other residues (two chains with the same
    identifier one after the other) is an error, and so is a file with one record per residue, which is not all-atom;
    missing residues are not detected."""
    residues, last = {}, None
    with open(path) as pdb:
        for line in pdb:
            if line.startswith('ENDMDL'):
                break
            if not line.startswith('ATOM') or line[16] not in ' A':
                continue
            atom = line[12:16].strip()
            element = line[76:78].strip().upper() or atom.lstrip('0123456789')[:1].upper()
            if element in ('H', 'D'):
                continue
            key = (line[72:76].strip() or line[21], line[22:27])
            name = line[17:20].strip()
            if key != last and key in residues:
                raise ValueError('%s: residue %s %s of chain %s comes back after other residues: two chains with the '
                                 'same identifier one after the other?' % (path, name, key[1].strip(), key[0]))
            last = key
            residues.setdefault(key, (name, {}))[1][atom] = (
                element, [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if residues and all(len(atoms) == 1 for name, atoms in residues.values()):
        raise ValueError('%s has one record per residue: it is not an all-atom file (a file with one particle per '
                         'residue is read with --pdb)' % path)
    return [(chain, number, name, atoms) for (chain, number), (name, atoms) in residues.items()]


def map_residues(path, residues):
    """One particle per residue of read_residues() of the file path, at the geometric centre of the heavy atoms of its
    side chain (all but BACKBONE), or at the alpha carbon for GLY, ALA and PRO: the residue names, the chain of each
    particle and the positions in nm, as read_beads().  A residue that is not one of the 20 amino acids, or without
    the atoms that it needs, is an error."""
    names, chains, positions = [], [], []
    for chain, number, name, atoms in residues:
        if name not in MASSES:
            raise ValueError('%s: residue %s %s of chain %s is not one of the 20 amino acids' % (
                path, name, number.strip(), chain))
        if name in CALPHA:
            if 'CA' not in atoms:
                raise ValueError('%s: residue %s %s of chain %s has no CA' % (path, name, number.strip(), chain))
            position = atoms['CA'][1]
        else:
            side = [xyz for atom, (element, xyz) in atoms.items() if atom not in BACKBONE]
            if not side:
                raise ValueError('%s: residue %s %s of chain %s has no side-chain atom' % (
                    path, name, number.strip(), chain))
            position = np.mean(side, axis=0)
        names.append(name)
        chains.append(chain)
        positions.append(position)
    return names, chains, 0.1*np.array(positions)


def read_reference(path, names, chains, domains):
    """The reference structure of the folded domains: the positions (nm) of the particles of the structure (names,
    chains) in the all-atom PDB file path, placed as the model places them (map_residues()), and the residues of the
    file (read_residues()).  check_reference() stops unless the file holds the residues of the structure, and
    check_domains() unless every domain (first, last), counted from 1 in the whole structure, lies inside one chain;
    without domains the reference would not be used, which is an error too."""
    if not domains:
        raise ValueError('the reference structure %s gives the geometry of the folded domains, and there are none: '
                         'give them (--domain or --domains)' % path)
    residues = read_residues(path)
    check_reference(path, residues, names, chains)
    check_domains(domains, chains)
    return map_residues(path, residues)[2], residues


def check_reference(path, residues, names, chains):
    """Stop unless the reference structure of path (its read_residues()) holds the residues of the structure (names,
    chains) one by one, complete: the same chains in the same order, with the same identifiers and lengths, the same
    amino acid at every position, and every residue with the heavy atoms of HEAVY_ATOMS, by name, and no others but
    the second oxygen of the C-terminal residue (TERMINAL_OXYGENS)."""
    others = [chain for chain, number, name, atoms in residues]
    ours = [(chains[start], end - start) for start, end in chain_ranges(chains)]
    theirs = [(others[start], end - start) for start, end in chain_ranges(others)]
    if len(ours) != len(theirs):
        raise ValueError('%s holds %d chain(s) and the structure %d: the reference must hold the chains of the '
                         'structure, in the same order' % (path, len(theirs), len(ours)))
    for k, (one, other) in enumerate(zip(ours, theirs)):
        if one != other:
            raise ValueError('%s: chain %d is %r with %d residues, and in the structure %r with %d: the reference must '
                             'hold the chains of the structure, in the same order, with the same identifiers' % (
                                 path, k + 1, other[0], other[1], one[0], one[1]))
    for i, (chain, number, name, atoms) in enumerate(residues):
        if name != names[i]:
            raise ValueError('%s: residue %s %s of chain %s is %s in the structure (its residue %d): the reference '
                             'must have the sequence of the structure' % (path, name, number.strip(), chain, names[i],
                                                                         i + 1))
        missing = [atom.split('/')[0] for atom in HEAVY_ATOMS[name] if not set(atom.split('/')) & set(atoms)]
        if missing:
            raise ValueError('%s: residue %s %s of chain %s lacks the heavy atoms %s: complete the reference structure'
                             % (path, name, number.strip(), chain, ' '.join(missing)))
        known = {other for atom in HEAVY_ATOMS[name] for other in atom.split('/')} | set(TERMINAL_OXYGENS)
        unknown = sorted(set(atoms) - known)
        if unknown:
            raise ValueError('%s: residue %s %s of chain %s has atoms that %s does not have, %s: the reference must be '
                             'the protein, with the names of the atoms in the PDB' % (path, name, number.strip(), chain,
                                                                                     name, ' '.join(unknown)))


def check_domains(domains, chains):
    """Stop at a folded domain, (first, last) counted from 1 in the whole structure, that does not lie inside one
    chain of the structure (chains, as in read_beads())."""
    ranges = chain_ranges(chains)
    for first, last in domains:
        if not any(start < first <= last <= end for start, end in ranges):
            raise ValueError('the folded domain %d-%d does not lie inside one chain of the structure, which has %d '
                             'residues in %d chain(s)' % (first, last, len(chains), len(ranges)))


def domain_rmsd(positions, reference, domains):
    """For every domain (first, last), counted from 1, the root mean square distance (nm) between its particles in
    positions and in reference, after the rotation and translation that make it smallest (W. Kabsch, Acta Cryst. A
    32, 922 (1976))."""
    values = []
    for first, last in domains:
        a = positions[first - 1:last] - positions[first - 1:last].mean(axis=0)
        b = reference[first - 1:last] - reference[first - 1:last].mean(axis=0)
        u, s, vt = np.linalg.svd(a.T @ b)
        s[-1] *= np.sign(np.linalg.det(u @ vt))       # a rotation, not a reflection
        values.append(math.sqrt(max(0.0, ((a*a).sum() + (b*b).sum() - 2*s.sum())/len(a))))
    return values


def reference_summary(path, positions, reference, domains):
    """One line on the reference structure: where the particles sit in it, and for every folded domain the RMSD
    between the starting structure (positions) and the reference (domain_rmsd(); the mean and the largest for more
    than three domains)."""
    rmsd = domain_rmsd(positions, reference, domains)
    if len(rmsd) > 3:
        k = int(np.argmax(rmsd))
        text = 'mean %.3f nm over %d domains, largest %.3f nm (%d-%d)' % (np.mean(rmsd), len(rmsd), rmsd[k],
                                                                         *domains[k])
    else:
        text = ', '.join('%.3f nm (%d-%d)' % (value, first, last) for value, (first, last) in zip(rmsd, domains))
    return 'Reference %s: elastic network from its %s; RMSD of the domains from the starting structure %s' % (
        path, MAPPING, text or 'none')


def write_beads(path, names, chains, positions, box=None):
    """Write the particles to a PDB file that read_beads() of COCOMO2 and OPEP8 reads: a REMARK with the model and
    where its particles sit, then one ATOM record per residue, named CA, with the position in A, the chain as chain
    identifier (its first character) and segment identifier (its first four), and the residues numbered from 1 in
    each chain.  Two different chains one after the other with the same first four characters, or a chain of more
    than 9999 residues, would not be read back as they are: they are an error."""
    for i in range(1, len(chains)):
        if chains[i] != chains[i - 1] and chains[i][:4] == chains[i - 1][:4]:
            raise ValueError('chains %s and %s, one after the other, have the same segment identifier %s in a PDB '
                             'file' % (chains[i - 1], chains[i], chains[i][:4]))
    for start, end in chain_ranges(chains):
        if end - start > 9999:
            raise ValueError('chain %s has %d residues: a PDB file numbers at most 9999' % (chains[start], end - start))
    with open(path, 'w') as pdb:
        pdb.write('REMARK   1 %s %s, %s\n' % (BEADS_REMARK, MODEL, MAPPING))
        if box is not None:
            pdb.write('CRYST1%9.3f%9.3f%9.3f  90.00  90.00  90.00 P 1           1\n' % tuple(10*box_sides(box)))
        number = 0
        for i, (name, chain, xyz) in enumerate(zip(names, chains, 10*np.asarray(positions))):
            number = 1 if i == 0 or chain != chains[i - 1] else number + 1
            pdb.write('ATOM  %5d  CA  %3s %1s%4d    %8.3f%8.3f%8.3f  1.00  0.00      %-4s C\n' % (
                (i + 1) % 100000, name, chain[:1], number, xyz[0], xyz[1], xyz[2], chain[:4]))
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


def create_system(types, box, bonds=(), enm_pairs=(), cutoff=CUTOFF, switch=SWITCH, restrained=(), positions=None,
                  restraint_k=RESTRAINT_K):
    """An OpenMM System with the OPEP8 model, in a rectangular periodic box: box is one side (nm), of a cubic box, or
    three (box_sides()).

    types come from residue_types(), bonds from chain_bonds(), enm_pairs from elastic_network().  The forces are in
    groups 0 (chain bonds), 1 (elastic network) and 2 (nonbonded terms, nonbonded_force()).  With restrained, from
    restrained_particles(), the restraints of restraint_force() hold those particles at their rows of positions (nm),
    with the constant restraint_k, in group RESTRAINT_GROUP.
    """
    unknown = sorted(set(types) - set(TYPES))
    if unknown:
        raise ValueError('types not in OPEP8: %s' % ', '.join(unknown))
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*box_vectors(box))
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
    if len(restrained):
        restraints = restraint_force(restrained, positions, restraint_k)
        restraints.setForceGroup(RESTRAINT_GROUP)
        system.addForce(restraints)
    return system


def energies(context):
    """Potential energy (kJ/mol) of the chain bonds, the elastic network and the nonbonded terms."""
    return [context.getState(getEnergy=True, groups={group}).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole) for group in range(3)]


if __name__ == '__main__':
    sys.exit('opep8.py holds the OPEP8 model; run main.py in this directory')
