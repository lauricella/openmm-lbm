# openmm-lbm
OpenMM plugin coupling molecular dynamics to a thread-safe lattice Boltzmann fluid (D3Q19, regularized collision, Guo
forcing) for coarse-grained simulations with hydrodynamics. Particles exchange friction and thermal noise with the
fluid. Native OpenMM plugin with Reference, CUDA, OpenCL and HIP platforms.

**Version 0.6.11 (2026-12-21).** The fluid, solid walls (bounce-back or regularized), open faces with an imposed
velocity, density or both, thermal fluctuations of the fluid and the particle-fluid coupling, with the explicit or the
centred drag, at the nearest node or through an interpolation stencil, run on all platforms (Reference, CUDA, OpenCL,
HIP), with one domain or with the lattice divided over MPI ranks, one GPU per rank ([running on several
GPUs](docs/user_guide/parallel.md)); the platforms agree with each other.
Version 0.6.11 warns when the explicit drag reaches the stability limit of the heaviest coupled particle alone
with its cell, below `friction*dt = 1`, and recommends the centred drag
([troubleshooting](docs/user_guide/troubleshooting.md#error-messages)), and its documentation gives the linear
stability of the explicit drag, the momentum balance with the walls and the origin of the regularized walls and
open faces in the thread-safe boundary condition; apart from the warnings, the C++ code of the plugin computes what
version 0.6.10 computed.
Version 0.6.10 runs the OPEP8 example in a Couette or a Poiseuille flow between walls (`--flow`,
[examples](examples/README.md#opepmainpy-and-opepopep8py)), moves the walls and flows of the examples to a module of
their own ([fluid/flow.py](examples/README.md#fluidflowpy)), documents every option and reusable function of the
examples, and corrects the collection of VTK files at a restart; the C++ code of the plugin is unchanged.
Version 0.6.9 lets the COCOMO2 and OPEP8 examples run in rectangular boxes, with three different sides
([rectangular boxes](examples/README.md#rectangular-boxes)), adds the finite-size correction of the diffusion
coefficients in a periodic box, cubic or rectangular
([diffusion in a finite periodic box](docs/user_guide/finite_size.md)), tests the coupling in a rectangular box on
every platform and the domain decomposition on a lattice with three different sides, and says where the ranks of a
run on several GPUs write their files ([launching](docs/user_guide/parallel.md#launching)); the C++ code of the plugin
is unchanged.
Version 0.6.8 extends the examples of the coarse-grained models of proteins, COCOMO2 and OPEP8: the OPEP8 model apart
from its run, which has parameter sets, output files and restarts as the COCOMO2 example; in all their scripts the
interpolation stencil and the density of the fluid, particles held in place by harmonic restraints, all-atom and
one-bead-per-residue structures, a reference structure for the elastic network and the surfaces of the folded
domains, independent of the starting positions
([the reference structure](examples/README.md#the-reference-structure-of-the-folded-domains)), and a check of the
inputs at a restart.
Version 0.6.7 adds an example with another coarse-grained model of proteins, OPEP8, with folded domains and
disordered regions ([examples](examples/README.md#opepmainpy-and-opepopep8py)), and explains how to hold coupled
particles in place with a restraint
([particles held in place](docs/user_guide/api_reference.md#particles-held-in-place)).
Version 0.6.6 adds two examples of a protein in a flow out of equilibrium, a double Couette flow
between moving open faces and a Poiseuille flow between walls, with a repulsive wall potential for the beads
([examples](examples/README.md)), lets the COCOMO2 examples run several proteins, each with its own elastic network,
and describes and validates the plugin on its own. Version 0.6.5 makes the viscosity and the temperature the
inputs of every example and of the documentation, aligns the protein kick with the diffusion example (SOD1, a fluctuating
fluid, kicks at a temperature averaged over seeds), adds `examples/cocomo/surface.py` for the surface file of a protein
and the corrections of a test of the tutorial; version 0.6.4 gives the units of the output files (the DCD files of
OpenMM in Å, those of the plugin in nm), version 0.6.3 describes the viscosity of the SOD1 examples (five times
that of water) and validates them at the viscosity of water, version 0.6.2 adds the temperature of the fluctuating fluid
to the diffusion example, takes the temperature of the beads in the examples from the reporter of the plugin and
proofreads the documentation, and version 0.6.1 corrects the description of the Guo forcing in `docs/theory.md`, all
with the C++ code of version 0.6.0. Version 0.6.0 makes the coupling through the three-point and Keys stencils faster on
the GPUs (up to 41% shorter steps with many particles), and version 0.5.1 the domain decomposition with coupled
particles, both with the same results (in one case on CUDA up to rounding, see the CHANGELOG). New in version 0.5.0: the
interpolation stencils of the coupling, trilinear, three-point and Keys (`setInterpolationStencil()`, [step by
step](docs/user_guide/interpolation.md)); open faces with both the density and the velocity imposed (`DensityVelocity`);
with a fluctuating fluid, regularized walls and `DensityVelocity` faces exactly at equilibrium for
$`0.586 \le \tau \le 3.41`$, while `Density` faces are refused; see the [CHANGELOG](CHANGELOG.md), the [user
guide](docs/user_guide/README.md#what-works-in-this-version) and `docs/validation.md`.

## Requirements

- OpenMM 8.3 to 8.6 (the plugin is built against, and tested with, each minor version in this range: the
  continuous integration runs the tests on the CPU, with the Reference and OpenCL platforms; CUDA and OpenCL on GPUs
  are tested by hand on the lowest and highest version, and HIP is compiled but not tested).
- CMake, SWIG and Python to build the plugin and its Python wrapper.

## Building

The plugin is built like other OpenMM plugins, against an existing OpenMM installation, and is
usually installed into that same installation. The [installation guide](docs/user_guide/installation.md)
does it step by step from nothing, for users new to conda and OpenMM. In short, with OpenMM from
conda-forge:

```bash
conda create -n lbm -c conda-forge openmm=8.6.1 cmake make swig=4.5.1 numpy cxx-compiler pytest
conda activate lbm
# optional: the CUDA platform needs nvcc (for example conda-forge cuda-nvcc, matching the
# CUDA version of OpenMM); the OpenCL platform needs ocl-icd and the OpenCL headers.
mkdir build && cd build
cmake .. -DOPENMM_DIR=$CONDA_PREFIX -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX
make -j
make install
make PythonInstall
```

CMake builds every GPU platform (`LBM_BUILD_CUDA_LIB`, `LBM_BUILD_OPENCL_LIB`, `LBM_BUILD_HIP_LIB`) that both
the OpenMM in `OPENMM_DIR` has (its header and its library) and the system can compile, and the Python wrapper
(`LBM_BUILD_PYTHON_WRAPPERS`) if SWIG and Python with the OpenMM module, NumPy, setuptools and pip are
installed. It says why it leaves a part out, and ends with the list of what it builds, for example
`-- openmm-lbm 0.6.11: platforms to build: Reference, CUDA, OpenCL; Python wrapper: yes; MPI: no`. An option set to `ON`
for a part that cannot be built stops `cmake` with an error. CMake also prints the version of OpenMM it found
and stops with an error if it is older than 8.3 (it warns if it is newer than 8.6, the newest tested version).
All the checks, options and messages are in
[section 12 of the installation guide](docs/user_guide/installation.md#12-what-cmake-checks-and-the-build-options).
The option `-DLBM_DEBUG=ON` adds diagnostics of the fluid (see `docs/theory.md`, section 6). The option
`-DOPENMM_LBM_MPI=ON` builds the decomposition of the lattice over MPI ranks, one GPU per rank
([running on several GPUs](docs/user_guide/parallel.md)).

The Python wrapper must be generated by the same SWIG version as the OpenMM Python module,
otherwise OpenMM does not recognize an `LBMForce` as a `Force` (for example in
`System.addForce()`). CMake checks it and stops with an error that names the version to install;
for example OpenMM 8.3.1 from conda-forge needs `swig=4.3.1` and OpenMM 8.6.1 needs `swig=4.5.1`.

## Testing

```bash
cd build
ctest --output-on-failure          # C++ tests: serialization, Reference, and each GPU platform
                                   # in single, mixed and double precision
cd ../python/tests && python -m pytest
```

With `-DOPENMM_LBM_MPI=ON`, `ctest` also runs `TestMPIReferenceLBMForce` with two MPI ranks, and
`mpirun -n 4 python python/tests/mpi_decomposition.py 2 2 1` compares the decomposition with one domain
([validation](docs/validation.md#domain-decomposition-pythontestsmpi_decompositionpy-mpi)).

## Usage

```python
import openmm as mm
import openmm.unit as unit
from openmmlbm import LBMForce

system = ...                                   # a periodic System with a rectangular box
force = LBMForce()
force.setGridSize(30, 30, 30)                  # cubic lattice cells spanning the box
force.setFluidDensity(602.214*unit.dalton/unit.nanometer**3)
force.setKinematicViscosity(1.0035*unit.nanometer**2/unit.picosecond)
force.setFriction(5/unit.picosecond)
force.setTemperature(300*unit.kelvin)
for i in range(system.getNumParticles()):
    force.addParticle(i)
system.addForce(force)

integrator = mm.VerletIntegrator(0.01*unit.picosecond)   # drag and noise are part of LBMForce
context = mm.Context(system, integrator, mm.Platform.getPlatformByName('CUDA'),
                     {'Precision': 'mixed'})
density, velocity = force.getFluidFields(context)
```

The fluid is stored in the "mixed" type of the platform: single precision in `single` mode, double
precision in `mixed` and `double` mode. `mixed` is recommended for production.

The drag has two time discretizations, chosen with `force.setDragScheme()` before the Context is created:
`LBMForce.Explicit`, the default, and `LBMForce.Centered`, stable for any friction, which requires
`LBMForce` to be the last force of the System. See
[choosing the drag](docs/user_guide/lattice.md#choosing-the-drag).

The state of the fluid is not part of OpenMM checkpoints: save and continue a run with
`openmmlbm.saveCheckpoint()`, `openmmlbm.loadCheckpoint()` or `openmmlbm.LBMCheckpointReporter`, which keep
the OpenMM checkpoint and the fluid together ([restart](docs/user_guide/restart.md)).

## Documentation

- [docs/user_guide/](docs/user_guide/README.md): user guide. Installation step by step, a tutorial
  for newcomers to OpenMM, every method of `LBMForce` explained, how to choose the lattice parameters
  and the drag, and complete examples (channel flow between walls, monitoring, restarts, serialization,
  `openmm.app.Simulation`, Couette flow and a duct between open faces).
- [examples/](examples/README.md): example scripts (a kicked bead, thermalization, a bead in a uniform
  flow, a fluid started from a shear wave, and proteins with the COCOMO2 model: diffusion of SOD1 and
  of a disordered protein, kicks of a peptide and of ubiquitin, SOD1 in a Couette and in a Poiseuille flow; a
  protein with the OPEP8 model, folded domains and disordered regions, also in a Couette or a Poiseuille flow).
- [docs/theory.md](docs/theory.md): model, units and conventions.
- [docs/architecture.md](docs/architecture.md): structure of the code.
- [docs/validation.md](docs/validation.md): tests, tolerances and measured values.
- [CONTRIBUTING.md](CONTRIBUTING.md): rules for contributors.

An artificial intelligence agent was used to produce the documentation.

## Authors

- Luis Enrique Coronas-Serna, Laboratoire de Biochimie Théorique, Institut de Biologie Physico-Chimique (IBPC), CNRS,
  Paris, France
- Marco Lauricella, Istituto per le Applicazioni del Calcolo "Mauro Picone" (IAC), Consiglio Nazionale delle Ricerche
  (CNR), Rome, Italy
- Andrea Montessori, Department of Civil, Computer Science and Aeronautical Technologies Engineering, Roma Tre
  University, Rome, Italy
- Simone Melchionna, Istituto per le Applicazioni del Calcolo "Mauro Picone" (IAC), Consiglio Nazionale delle Ricerche
  (CNR), Rome, Italy
- Fabio Sterpone, Laboratoire de Biochimie Théorique, Institut de Biologie Physico-Chimique (IBPC), CNRS, Paris, France

## License

MIT License, copyright the Authors listed above. See [LICENSE](LICENSE), which also contains the
notice of the OpenMM example plugin from which the plugin structure is derived.

## Citing

See [CITATION.cff](CITATION.cff).
