# Contributing to openmm-lbm

These rules apply to everyone who works on this repository. They exist so that the code stays correct,
reproducible and understandable by someone who arrives without any prior context.

## Approvals and procedure

- The maintainer is Marco Lauricella. His explicit approval is required for:
  - pushes to `main`, tags and releases;
  - changes to the physics or the numerics;
  - changes to the public API;
  - changes to the repository visibility.
- API and release decisions are discussed with the other authors.
- Work in small steps: observe, verify, change one thing, verify again.

## Language and style

- **Language.** English for code, comments, documentation, commit messages and issues.
- **Code style.** Follow OpenMM and the official example plugin (`openmm/openmmexampleplugin`):
  - C++ as in OpenMM;
  - classes in `CamelCase`, methods in `camelCase`;
  - Doxygen comments in public headers;
  - 4-space indentation;
  - one public class per file (small helper classes may live in the file that uses them);
  - test programs named `Test*.cpp`, with a `main()` that returns 0 on success and 1 on failure.
- **Comments.** Match the density of the surrounding code and explain why, not what.

## Physics and numerics

- **The algorithm** (`docs/theory.md`):
  - D3Q19 with regularized, thread-safe collision (populations rebuilt from moments up to second order);
  - Guo forcing with prefactor 1/2;
  - exact weakly compressible density convention;
  - explicit Euler-Maruyama particle–fluid coupling at the half step, and the centred drag (section 2);
  - bounce-back and regularized walls, open faces (section 1), the fluctuating fluid (section 7) and the
    interpolation stencils of the coupling (section 9).

  The results of the existing schemes are fixed by the tests of `docs/validation.md`: a change that alters them is a defect, unless a written decision says otherwise.
- **Changes to the physics** (fluctuating LB, interpolation, boundaries; the centred drag followed this rule) require three things:
  - a written derivation in `docs/theory.md`;
  - a test that checks it;
  - a comparison with reference values (exact solutions, theory, or independent codes), with their protocol, platform and version (the details of the runs are kept in the notes of the maintainers).
- **Units.** The public API uses OpenMM units only. Lattice units stay internal; the conversion is documented in `docs/theory.md` (section 3) and done with the same factors on every platform (`docs/architecture.md`, Invariants).

## Tests and acceptance

- **All platforms aligned.** Every feature, physical or not, is implemented and tested on every platform: Reference, CUDA, OpenCL and HIP (HIP at least built, where no AMD GPU is available). A feature available on one platform only may exist on `develop` as an intermediate step, with a clear error on the other platforms, but it does not reach `main` or a release. The same tests run on every platform, with tolerances tied to the precision mode.
- **Everything is documented**, including results that are negative or contradict an expectation, with their numbers and protocol (`docs/theory.md`, `docs/validation.md`).
- **Mandatory before every release: the documentation is complete.** Before the version commit and the tag, check the documentation against the code:
  - every public method of `LBMForce`, every value of its enumerations and every function and class of the Python module, with the arguments of the reporters, in `docs/user_guide/api_reference.md`;
  - every option of every script in `examples/`, described with its example or among the common options of `examples/README.md`, and no option described that a script does not have;
  - every reusable function of the modules of the examples (`cocomo2.py`, `opep8.py`, `finite_size.py`) in `examples/README.md` or in the user guide;
  - every entry of the new section of `CHANGELOG.md`, in the user guide or in `examples/README.md`.

  A gap found after the tag goes into the next version: a published tag is not changed.
- **Green tests before merging.** No commit reaches `main` with failing tests. Tests run on every available platform (Reference, CUDA, OpenCL, and HIP where possible), in the `single`, `mixed` and `double` precision modes, and, for the domain decomposition, with the plugin built with `OPENMM_LBM_MPI`: `TestMPIReferenceLBMForce` and `python/tests/mpi_decomposition.py` with several decompositions on every platform.
- **Every new feature comes with a test**, and every fixed defect with a regression test.
- **Reference values** (smoke tests, single-particle drag and finite-size mobility, …) live in a versioned file, with tolerances and provenance.
- **Continuous integration.** GitHub CI builds the Reference, OpenCL and CUDA platforms and the Python wrapper against each supported OpenMM version, runs the C++ tests of serialization, Reference and OpenCL on CPU (PoCL) and the Python tests, and builds the HIP platform against OpenMM 8.6. The CUDA and HIP platforms are built but not run there. One more job builds with MPI (`OPENMM_LBM_MPI`, OpenMM 8.6, Open MPI) and runs the domain decomposition on CPUs: `TestMPIReferenceLBMForce`, the Python tests, `python/tests/mpi_decomposition.py` with two, four and eight ranks on the Reference platform, on the default lattice and on one of 8 x 10 x 12 nodes, and with OpenCL, each run checked with `devtools/check_mpi_decomposition.py` (exit code, `FAILED` lines, every line of every rank), and `python/tests/mpi_abort.py`. GPU tests are run on a GPU machine, and their outcome is recorded with the platform and the version.
- **Mandatory before every release: the domain decomposition on GPUs.** The CI has no GPU, so nothing there runs the decomposition on the CUDA, OpenCL or HIP platforms, the exchange of the populations from GPU to GPU, or several nodes; every CI run shows a warning that says so. Before every release run `python/tests/mpi_decomposition.py` on GPUs: CUDA in single, mixed and double precision and OpenCL, with the blocks divided along x, along y and z, and along all three, on the default lattice and on one with three different sides (`--grid 8 10 12`), on one node with several GPUs and on two nodes (`mpirun -n 4 python python/tests/mpi_decomposition.py 2 2 1 --platform CUDA --precision mixed --devices 4`, and so on), and record the outcome with the release. A run passes if `mpirun` exits with code 0, no line has `FAILED`, and every rank has printed all its lines (a run that stops early or hangs prints no `FAILED`): check each log with `python devtools/check_mpi_decomposition.py out.txt <exit code> <the arguments of the run>`, which needs only Python. The script writes its MPI-IO files in the working directory: on one node a local disk will do; on two nodes it must be a file system shared by the nodes on which the POSIX locks of MPI-IO work (Open MPI's OMPIO locks the files on NFS, and with an NFS server that refuses concurrent locks the ranks wait in `fcntl()` forever).
- **OpenCL on NVIDIA GPUs with an older driver.** When the CUDA forward-compatibility libraries (`cuda-compat`) are on `LD_LIBRARY_PATH`, which the CUDA platform needs if the driver is older than the CUDA version of OpenMM, the NVIDIA OpenCL driver crashes intermittently while compiling kernels, also without this plugin. Run the CUDA tests with those libraries and the OpenCL tests (`ctest -R OpenCL`, `pytest -k OpenCL`) without them.

## Supported OpenMM versions

- **Supported range: OpenMM 8.3 to 8.6.** The range is declared in `README.md`. CMake reads the version of the OpenMM in `OPENMM_DIR` from its library (`Platform::getOpenMMVersion()`, with that library preloaded so that another OpenMM on the library path does not interfere), stops with an error below the minimum and warns above the newest tested version; it also always checks for `openmm/common/ComputeSort.h`. The minimum is 8.3 because the plugin uses `ComputeSort`, which entered the OpenMM common compute layer in 8.3.0.
- **What "supported" means.** A compiled plugin is tied to the OpenMM version it was built against. "Supported" therefore means that the plugin builds, and passes all tests, against every minor version in the range.
- **Test matrix.** Continuous integration builds and tests against every minor version in the range (Reference and OpenCL on CPU). GPU tests run on the minimum and on the maximum version.
- **New OpenMM releases** are added to the test matrix and, once the tests pass, to the supported range.
- **Raising the minimum** requires a written reason, recorded in `CHANGELOG.md`.

## Determinism and portability

- **No atomic operations in the plugin kernels.** Per-cell sums use sorting with unique keys followed by segmented reductions, with one writer per cell (as in A. Kassen, V. Shankar and A. L. Fogelson, Int. J. High Perform. Comput. Appl. 36, 443 (2022); `docs/theory.md`, section 2). Given the same input and seed, results are bitwise identical on the same device. Tests use fixed seeds.
- **Portable kernels.** They are written only in the OpenMM common compute dialect (`platforms/common/src/kernels/*.cc`). No CUDA-specific code is allowed outside the kernel factories.
- **Dependencies.** OpenMM in the supported range (see above), CMake, SWIG, and Python with NumPy, setuptools and pip (pytest for the tests) only; for the domain decomposition, optionally, an MPI library (its C API only). No thrust or CUB.

## Licensing and code provenance

- **License header.** Every C++, kernel and Python source file starts with the MIT header (CMake files excepted; in Python the same text in `#` comments):

  ```
  /* -------------------------------------------------------------------------- *
   *                                 openmm-lbm                                 *
   * -------------------------------------------------------------------------- *
   * Copyright (c) 2026 the Authors (see README.md).                            *
   * SPDX-License-Identifier: MIT                                               *
   * -------------------------------------------------------------------------- */
  ```

- **Files derived from `openmm/openmmexampleplugin`** keep its copyright notice (Stanford University and the Authors), as the MIT license requires.
- **Do not copy code from projects under incompatible licenses** (for example GPL or AGPL lattice Boltzmann codes such as Palabos). Ideas may be reimplemented from scratch and cited.
- **Third-party code** is accepted only under MIT-compatible licenses (MIT, BSD, Apache 2.0), with attribution.
- **Literature** is cited in `docs/` and in `CITATION.cff`.

## Git workflow

- **Branches.** `main` is stable and always green. Development happens on `develop` or on topic branches (`feature/...`), merged after the tests pass.
- **Commits.** Small and focused, authored by the person who signs them.
- **Do not commit** build artefacts, data, simulation output or system files.
- **Versions.** Semantic versioning (`0.x` while the API may still change), annotated tags, and a `CHANGELOG.md`.

## Documentation

The documentation is written for users and developers. It must be complete enough that a newcomer can build the plugin, run the tests and understand why the code is written the way it is, from these files alone:

| File | Content |
|---|---|
| `README.md` | what the plugin does, installation, minimal example, authors, license, how to cite |
| `docs/theory.md` | model (regularized D3Q19, weakly compressible, Guo forcing; walls and open faces; fluctuating fluid), Euler-Maruyama coupling with the explicit and the centred drag, time levels (leapfrog, half step), units and conversions, the domain decomposition (section 8), the interpolation stencils (section 9), equations with references |
| `docs/architecture.md` | file map; data flow within one step; invariants (one fluid update per step, no atomics, kernel order); how to add a platform or a kernel |
| `docs/validation.md` | tests, reference values, tolerances, how to reproduce them |
| `docs/user_guide/` | user guide: installation, tutorial, getting started, the lattice, API reference, restarts, examples, interpolation stencils, troubleshooting, glossary, running on several GPUs; its Python blocks are checked with `devtools/check_user_guide.py` |
| `CONTRIBUTING.md` | this file |
| `CHANGELOG.md`, `CITATION.cff` | version history; citation, with authors in the order of the README |

Rules for the documentation:
- Every non-obvious choice (physics, numerics, conventions, units, time levels) is written once, with its reason and its reference.
- It is updated in the same commit as the code that changes it.
- Only publishable content: no machine-specific paths, accounts or private e-mail addresses, and no unpublished results without the authors' agreement.
