# --------------------------------------------------------------------------
# openmm-lbm
# Copyright (c) 2026 the Authors (see README.md).
# SPDX-License-Identifier: MIT
# --------------------------------------------------------------------------

"""The COCOMO2 coarse-grained model of proteins for OpenMM: one bead per residue.

Written for these examples from the description of the model in

    A. Jussupow, D. Bartley, L. J. Lapidus, M. Feig, "COCOMO2: A coarse-grained model for interacting
    folded and disordered proteins", J. Chem. Theory Comput. 21, 2095-2107 (2025) (CC-BY 4.0),

which extends COCOMO (G. Valdes-Garcia, L. Heo, L. J. Lapidus, M. Feig, J. Chem. Theory Comput. 19,
669-678 (2023)).  Only proteins are covered, not nucleic acids.  The energy is

    U = U_bond + U_angle + U_ENM + U_short-range + U_electrostatic

- bonds between consecutive beads: harmonic, l0 = 0.38 nm, k = 4184 kJ/mol/nm^2;
- angles of three consecutive beads: harmonic, theta0 = 180 degrees, k = 4.184 kJ/mol/rad^2;
- elastic network inside folded domains: harmonic, k = 500 kJ/mol/nm^2, r0 the distance in the
  reference structure, for the pairs closer than 0.9 nm and at least three residues apart;
- short range: xi_ij 4 eps_ij [(sigma_ij/r)^10 - (sigma_ij/r)^5], sigma_i = 2 r_i 2^(-1/6),
  sigma_ij the arithmetic mean, eps_ij the geometric mean of eps_polar = 0.176 kJ/mol and
  eps_hydrophobic = 0.295 kJ/mol; an extra term of the same form with eps = 0.3 kJ/mol between
  Arg/Lys and Phe/Tyr/Trp (cation-pi) and with eps = 0.1 kJ/mol between aromatic residues (pi-pi);
- electrostatics: xi_ij (A_i A_j + A0_i + A0_j) exp(-r/kappa)/r, A_i = sign(q_i) sqrt(0.75 |q_i|),
  A0 = 0 for polar and 0.0002 kJ nm/mol for hydrophobic residues, kappa = 1 nm;
- all nonbonded terms cut at 3 nm with periodic boundaries, without switching, and excluded between
  bonded beads.

xi_ij = sqrt(xi_i xi_j) scales the nonbonded terms by the exposure of the residues: xi_i = 1 in
disordered regions, and min(S_i/S_ref,i, lambda)/lambda in folded domains, with S_i the solvent
accessible surface of residue i in the reference structure, S_ref,i that of the same amino acid in
an alanine helix, and lambda = 0.7 (eq 6 of the article).

Differences from the text of the article:
- the cation-pi and pi-pi terms, written in eq 5 as eps_ij + eps_mod inside the 10-5 potential, are a
  separate potential of the same form with eps_mod, which is the same energy;
- A0_ij is the sum A0_i + A0_j, while eq 7 writes the product.  With A0 = 0 or 0.0002 kJ nm/mol the
  difference is at most 4e-4 kJ nm/mol;
- eq 7 has a factor rho in front of the electrostatic term that the article does not define; it is 1
  here.

The table below gives, for each amino acid, the mass (Da), the charge (e), the radius r of the sphere
of the same volume (nm), and S_ref (nm^2, Table S2 of the supporting information of the article).

Several proteins.  A structure may hold several chains (several proteins, or several copies of one): read_beads()
gives the chain of every bead, bonds and angles join only consecutive beads of the same chain, and
chain_ranges() lists the chains in the order of the file.  Every folded chain has its own folded domains, given
by read_domains() from a file with one line per chain, in residue numbers counted from 1 inside each chain and
converted to the numbering of the whole structure; exposure() and elastic_network() take that list.  The elastic
network joins only beads of the same domain, so it never joins two chains, nor two domains of one chain: it holds
each folded structure on its own.  Springs between chains (a complex) are not part of the model here; they would
be extra forces added to the System.  read_surfaces() reads the surface of every residue from one file, or from
one file per chain ("-" for a chain without folded domain).

Structures.  read_beads() reads a coarse-grained PDB file with one bead per residue, from any source, and stops at
an all-atom file; alpha_carbon_beads() reads an all-atom file (read_residues()) and puts the beads at the alpha
carbons (map_residues()); write_beads() writes the beads to a file that read_beads() of COCOMO2 and of OPEP8
(../opep/opep8.py) reads, with a REMARK that names the model.  The two models place their particles differently
(OPEP8 at the centre of the side chain): a file of one model given to the other keeps its positions, and read_beads()
warns about it.

Reference structure.  The elastic network takes its distances, and the exposure its surfaces, from a reference
structure of the folded domains: by default the structure itself, with the surfaces of a file.  read_reference()
takes another one, all-atom, places the beads in it as alpha_carbon_beads() does, and stops unless it holds the
residues of the structure one by one and is complete (check_reference()) and unless every domain lies inside one
chain (check_domains()); residue_surfaces() computes the surface of every residue from its atoms, as surface.py.  The
starting positions and the reference are then independent: a structure taken from a run of another model, or from a
condensate, keeps the native geometry of its folded domains.  domain_rmsd() measures how far the starting structure
is from the reference.

Restraints.  Some beads can be held near their starting positions by harmonic springs, for example those that tie
a protein to a membrane (docs/user_guide/api_reference.md, "Particles held in place").  They are not part of the
model: restrained_particles() reads the beads to hold, restraint_force() builds the springs, and create_system()
adds them when it is given beads to hold.
"""

import math
import sys

import numpy as np
import openmm as mm

MODEL = 'COCOMO2'
MAPPING = 'alpha carbons'                       # where the beads sit, in the REMARK of write_beads()
BEADS_REMARK = 'openmm-lbm beads:'

#                 mass     charge  radius  S_ref
RESIDUES = {
    'ALA': (71.079, 0.0, 0.2845, 0.796),
    'ARG': (157.197, 1.0, 0.3567, 1.921),
    'ASN': (114.104, 0.0, 0.3150, 1.281),
    'ASP': (114.080, -1.0, 0.3114, 1.162),
    'CYS': (103.139, 0.0, 0.3024, 1.074),
    'GLN': (128.131, 0.0, 0.3311, 1.575),
    'GLU': (128.107, -1.0, 0.3279, 1.462),
    'GLY': (57.052, 0.0, 0.2617, 0.544),
    'HIS': (137.142, 0.0, 0.3338, 1.634),
    'ILE': (113.160, 0.0, 0.3360, 1.410),
    'LEU': (113.160, 0.0, 0.3363, 1.519),
    'LYS': (129.183, 1.0, 0.3439, 1.923),
    'MET': (131.193, 0.0, 0.3381, 1.620),
    'PHE': (147.177, 0.0, 0.3556, 1.869),
    'PRO': (98.125, 0.0, 0.3187, 0.974),
    'SER': (87.078, 0.0, 0.2927, 0.933),
    'THR': (101.105, 0.0, 0.3108, 1.128),
    'TRP': (186.214, 0.0, 0.3754, 2.227),
    'TYR': (163.176, 0.0, 0.3611, 2.018),
    'VAL': (99.133, 0.0, 0.3205, 1.232),
}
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
POLAR = {'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'HIS', 'LYS', 'SER', 'THR'}
CATIONIC = {'ARG', 'LYS'}
AROMATIC = {'PHE', 'TRP', 'TYR'}

EPS_POLAR, EPS_HYDROPHOBIC = 0.176, 0.295       # kJ/mol
A0_POLAR, A0_HYDROPHOBIC = 0.0, 0.0002          # kJ nm/mol
EPS_CATION_PI, EPS_PI_PI = 0.30, 0.10           # kJ/mol
BOND_LENGTH, BOND_K = 0.38, 4184.0              # nm, kJ/mol/nm^2
ANGLE_K = 4.184                                 # kJ/mol/rad^2
ENM_K, ENM_CUTOFF = 500.0, 0.9                  # kJ/mol/nm^2, nm
KAPPA = 1.0                                     # nm
CUTOFF = 3.0                                    # nm
LAMBDA = 0.7
RESTRAINT_K = 1000.0                            # kJ/mol/nm^2, the restraints (not part of the model)


def read_beads(path):
    """Read a coarse-grained PDB file with one bead per residue.

    Returns the residue names, the chain of each bead and the positions in nm (an N x 3 array).  The
    chain is the segment identifier (columns 73-76) if present, otherwise the chain identifier
    (column 22); consecutive beads of the same chain are bonded.  The file may come from anywhere: the
    position of each record is taken as it is, whatever the name of its atom.  check_one_per_residue() stops at
    a file with several records for a residue, as an all-atom file (alpha_carbon_beads() reads those), and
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
    unknown = sorted(set(names) - set(RESIDUES))
    if unknown:
        raise ValueError('residues not in the COCOMO2 table: %s' % ', '.join(unknown))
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


def alpha_carbon_beads(path):
    """Read an all-atom PDB file and place one bead per residue at its alpha carbon, as COCOMO2 does (the bond
    length of the model is the mean distance between consecutive alpha carbons).

    Returns the residue names, the chain of each bead and the positions in nm (an N x 3 array), as read_beads().
    The residues are those of read_residues(): only the ATOM records of the first model, with the first alternate
    location ("A" or blank); the chain is the segment identifier (columns 73-76) if present, otherwise the chain
    identifier (column 22); a residue is a chain with a residue number and insertion code.  A residue without CA is
    an error, and so is a residue whose records come back after those of other residues (two chains with the same
    identifier one after the other); missing residues are not detected, and the beads on the two sides of a gap would
    be bonded."""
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
    """One bead per residue of read_residues() of the file path, at its alpha carbon: the residue names, the chain of
    each bead and the positions in nm, as read_beads().  A residue that is not in the COCOMO2 table, or without CA, is
    an error."""
    names, chains, positions = [], [], []
    for chain, number, name, atoms in residues:
        if name not in RESIDUES:
            raise ValueError('%s: residue %s %s of chain %s is not in the COCOMO2 table' % (
                path, name, number.strip(), chain))
        if 'CA' not in atoms:
            raise ValueError('%s: residue %s %s of chain %s has no CA' % (path, name, number.strip(), chain))
        names.append(name)
        chains.append(chain)
        positions.append(atoms['CA'][1])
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


def residue_surfaces(residues, domains):
    """The solvent accessible surface (nm^2) of every residue of read_residues(), computed as surface.py computes it
    (Shrake and Rupley, the radii of surface.RADII, a probe of 0.14 nm, 960 points per atom; hydrogens left out), from
    the heavy atoms of its own chain: the other chains are left out, as with surface.py --chain, because the exposure
    describes the folded structure of each chain and the contacts between chains are the nonbonded terms of the
    model.  Only the chains with a folded domain (domains as in exposure()) are computed; the others are NaN, as a
    chain given "-" in read_surfaces()."""
    import surface
    chains = [chain for chain, number, name, atoms in residues]
    parts = []
    for start, end in chain_ranges(chains):
        if not any(start < first <= end for first, last in domains):
            parts.append(np.full(end - start, np.nan))
            continue
        positions, radii, owner = [], [], []
        for k, (chain, number, name, atoms) in enumerate(residues[start:end]):
            for atom, (element, xyz) in atoms.items():
                if element not in surface.RADII:
                    raise ValueError('atom %s of residue %s %s of chain %s: element %r not in the table of radii of '
                                     'surface.py' % (atom, name, number.strip(), chain, element))
                positions.append(xyz)
                radii.append(surface.RADII[element])
                owner.append(k)
        areas = surface.atom_areas(np.array(positions)/10.0, np.array(radii))
        parts.append(np.bincount(owner, weights=areas, minlength=end - start))
    return np.concatenate(parts)


def reference_summary(path, positions, reference, network, exposed, surfaces=None):
    """One line on the reference structure: where the beads sit in it, where the surfaces of the domains of the
    exposure scaling (exposed) come from, its atoms or the files surfaces (--surface), and for the domains of the
    elastic network (network) the RMSD between the starting structure (positions) and the reference (domain_rmsd();
    the mean and the largest for more than three domains)."""
    rmsd = domain_rmsd(positions, reference, network)
    if len(rmsd) > 3:
        k = int(np.argmax(rmsd))
        text = 'mean %.3f nm over %d domains, largest %.3f nm (%d-%d)' % (np.mean(rmsd), len(rmsd), rmsd[k],
                                                                         *network[k])
    else:
        text = ', '.join('%.3f nm (%d-%d)' % (value, first, last) for value, (first, last) in zip(rmsd, network))
    source = ''
    if exposed and surfaces:
        source = ', surfaces from %s' % ' '.join(surfaces)
    elif exposed:
        source = ', surfaces from its atoms, each chain alone'
    return 'Reference %s: elastic network from its %s%s; RMSD of the domains from the starting structure %s' % (
        path, MAPPING, source, text or 'none')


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


def exposure(names, sasa, domains, lam=LAMBDA):
    """Scaling factors xi of the nonbonded terms: 1 outside the folded domains, min(S/S_ref, lam)/lam
    inside.  sasa holds the solvent accessible surface of each residue (nm^2) in the reference
    structure, computed from the all-atom structure with atomic radii, as the reference surfaces S_ref of
    RESIDUES; domains is a list of (first, last) residue numbers, counted from 1, both included."""
    xi = np.ones(len(names))
    for first, last in domains:
        for i in range(first - 1, last):
            if np.isnan(sasa[i]):
                raise ValueError('residue %d lies in the folded domain %d-%d but has no surface (a chain given "-" '
                                 'in place of its surface file)' % (i + 1, first, last))
            xi[i] = min(sasa[i]/RESIDUES[names[i]][3], lam)/lam
    return xi


def elastic_network(positions, domains):
    """Pairs (i, j, r0) of the elastic network: beads of the same domain at least three residues apart
    and closer than 0.9 nm in the reference positions.  domains as in exposure()."""
    pairs = []
    for first, last in domains:
        for i in range(first - 1, last):
            for j in range(i + 3, last):
                r0 = float(np.linalg.norm(positions[j] - positions[i]))
                if r0 < ENM_CUTOFF:
                    pairs.append((i, j, r0))
    return pairs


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


def read_surfaces(paths, chains):
    """The solvent accessible surface of every residue (nm^2), from one file for the whole structure, or from one
    file per chain, in the order of the chains (chain_ranges()), with "-" in place of the file of a chain without
    folded domain, whose surfaces are then undefined (NaN; exposure() refuses them in a domain).  Every file must
    hold one value per residue of its chain, or of the structure."""
    ranges = chain_ranges(chains)
    if len(paths) == 1 and paths[0] != '-' and len(ranges) > 1:
        sasa = np.atleast_1d(np.loadtxt(paths[0]))
        if len(sasa) != len(chains):
            raise ValueError('%s holds %d values and the structure has %d beads: give one value per residue of the '
                             'structure, or one file per chain' % (paths[0], len(sasa), len(chains)))
        return sasa
    if len(paths) != len(ranges):
        raise ValueError('%d surface files for %d chains: give one file for the whole structure, or one per chain in '
                         'the order of the chains, with "-" for a chain without folded domain' % (
                             len(paths), len(ranges)))
    parts = []
    for k, (path, (start, end)) in enumerate(zip(paths, ranges)):
        if path == '-':
            parts.append(np.full(end - start, np.nan))
            continue
        values = np.atleast_1d(np.loadtxt(path))
        if len(values) != end - start:
            raise ValueError('%s holds %d values and chain %d (%s) has %d residues' % (
                path, len(values), k + 1, chains[start], end - start))
        parts.append(values)
    return np.concatenate(parts)


def folded_domains(chains, domain=None, enm_domain=None, domains=None, enm_domains=None):
    """The folded domains for the exposure scaling and for the elastic network, from the options of the scripts:
    one range of the whole structure (--domain, --enm-domain: (first, last) counted from 1) or a file with the
    domains of every chain (--domains, --enm-domains: read_domains()).  The elastic network takes the domains of
    the exposure unless it has its own; without a domain or domains file there is no exposure scaling.  The
    scripts fill in the default ranges of their structure before calling it (examples/README.md, Folded domains
    in the scripts).  A domain that does not lie inside one chain is an error (check_domains()).  Returns two lists
    of (first, last)."""
    exposed = read_domains(domains, chains) if domains else ([tuple(domain)] if domain else [])
    if enm_domains:
        network = read_domains(enm_domains, chains)
    elif enm_domain:
        network = [tuple(enm_domain)]
    else:
        network = exposed
    check_domains(exposed + network, chains)
    return exposed, network


def _pair_force(expression, names, xi, epsilon, cutoff, bonds):
    force = mm.CustomNonbondedForce(expression + '; sigma=0.5*(sigma1+sigma2); epsilon=sqrt(epsilon1*epsilon2); '
                                    'xi=sqrt(xi1*xi2)')
    for parameter in ('sigma', 'epsilon', 'xi'):
        force.addPerParticleParameter(parameter)
    for i, name in enumerate(names):
        force.addParticle([2*RESIDUES[name][2]*2**(-1/6), epsilon(name), xi[i]])
    force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    force.setCutoffDistance(cutoff)
    force.createExclusionsFromBonds(bonds, 1)
    return force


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
    """One line on the restraints: the number of beads, the numbers (from 1) of the first ten, and k."""
    numbers = ' '.join(str(i + 1) for i in restrained[:10]) + (' ...' if len(restrained) > 10 else '')
    return 'Restraints: %d bead%s (%s) held at their starting positions, k %g kJ/mol/nm^2' % (
        len(restrained), '' if len(restrained) == 1 else 's', numbers, k)


def create_system(names, chains, box, xi=None, enm_pairs=(), cutoff=CUTOFF, restrained=(), positions=None,
                  restraint_k=RESTRAINT_K):
    """An OpenMM System with the COCOMO2 model, in a rectangular periodic box: box is one side (nm), of a cubic box,
    or three (box_sides()).

    names and chains come from read_beads(); xi from exposure() (default: 1 for every bead, a
    disordered protein); enm_pairs from elastic_network().  With restrained, from restrained_particles(), the
    restraints of restraint_force() hold those beads at their rows of positions (nm), with the constant restraint_k.
    """
    n = len(names)
    xi = np.ones(n) if xi is None else np.asarray(xi)
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*box_vectors(box))
    for name in names:
        system.addParticle(RESIDUES[name][0])

    bonds = [(i, i + 1) for i in range(n - 1) if chains[i] == chains[i + 1]]
    bondForce = mm.HarmonicBondForce()
    for i, j in bonds:
        bondForce.addBond(i, j, BOND_LENGTH, BOND_K)
    system.addForce(bondForce)
    angleForce = mm.HarmonicAngleForce()
    for i in range(n - 2):
        if chains[i] == chains[i + 1] == chains[i + 2]:
            angleForce.addAngle(i, i + 1, i + 2, math.pi, ANGLE_K)
    system.addForce(angleForce)

    electrostatic = mm.CustomNonbondedForce('xi*(A1*A2 + Z1 + Z2)*exp(-r/kappa)/r; xi=sqrt(xi1*xi2)')
    electrostatic.addGlobalParameter('kappa', KAPPA)
    for parameter in ('A', 'Z', 'xi'):
        electrostatic.addPerParticleParameter(parameter)
    for i, name in enumerate(names):
        q = RESIDUES[name][1]
        electrostatic.addParticle([math.copysign(math.sqrt(0.75*abs(q)), q),
                                   A0_POLAR if name in POLAR else A0_HYDROPHOBIC, xi[i]])
    electrostatic.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    electrostatic.setCutoffDistance(cutoff)
    electrostatic.createExclusionsFromBonds(bonds, 1)
    system.addForce(electrostatic)

    shortRange = 'xi*4*epsilon*((sigma/r)^10 - (sigma/r)^5)'
    system.addForce(_pair_force(shortRange, names, xi, lambda name: EPS_POLAR if name in POLAR else EPS_HYDROPHOBIC,
                                cutoff, bonds))
    cationic = [i for i, name in enumerate(names) if name in CATIONIC]
    aromatic = [i for i, name in enumerate(names) if name in AROMATIC]
    if cationic and aromatic:
        force = _pair_force(shortRange, names, xi, lambda name: EPS_CATION_PI, cutoff, bonds)
        force.addInteractionGroup(cationic, aromatic)
        system.addForce(force)
    if aromatic:
        force = _pair_force(shortRange, names, xi, lambda name: EPS_PI_PI, cutoff, bonds)
        force.addInteractionGroup(aromatic, aromatic)
        system.addForce(force)

    if enm_pairs:
        enm = mm.HarmonicBondForce()
        for i, j, r0 in enm_pairs:
            enm.addBond(i, j, r0, ENM_K)
        system.addForce(enm)
    if len(restrained):
        system.addForce(restraint_force(restrained, positions, restraint_k))
    return system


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
