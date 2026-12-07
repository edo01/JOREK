# JOREK with JGX: the code of the PASC paper

[![License: LGPLv3](https://img.shields.io/badge/License-LGPLv3-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)
[![CITATION](https://img.shields.io/badge/CITATION-JOREK-green)](https://github.com/JOREK-Community/JOREK/blob/main/CITATION.cff)

This branch holds the code behind the paper *Porting Legacy Fortran Codes to GPUs Through a Backend-Independent C++ Layer in JOREK*
(PASC 2027): the JOREK GPU acceleration layer (JGX), the GPU kernel of the runaway-electron (RE) kinetic module written once and
run through four programming models (HIP, alpaka, Kokkos and OpenMP offloading), and the [results](results/README.md) of the paper
with the data and the scripts that draw every figure.

- [JGX](#jgx-the-jorek-gpu-acceleration-layer)
- [The GPU kernel of the RE module](#the-gpu-kernel-of-the-re-module)
- [Backends and versions](#backends-and-versions)
- [Building](#building)
- [Running](#running)
- [Results](#results)
- [About JOREK](#about-jorek), [License](#license), [Citing](#citing-jorek), [Community rules](#community-rules)

## JGX: the JOREK GPU acceleration layer

JOREK solves the 3D nonlinear extended MHD equations in realistic tokamak and stellarator geometries; its kinetic module couples
the fluid model to particle species described kinetically, such as runaway electrons. JOREK is written in Fortran, with more than
1 200 files and 270 000 lines of code. Porting such a code to GPUs with compiler directives keeps a single source, but ties both
the host and the device code to the maturity of one Fortran compiler. Moving the demanding routines to C++, where mature GPU
frameworks exist, usually duplicates code and couples the data layout to the function interfaces.

JGX starts from the observation that the C interoperability of Fortran 2003 is the one stable interface of a Fortran code. Placing
the boundary of the GPU code on this interface separates three choices that directive offloading ties together: the host compiler,
the device compiler and the GPU framework. JGX organizes the port into three independent layers, Fortran, C++ and device, joined by
C interfaces:

![The layers of JGX](results/figures/fig3_jgx_overview.png)

- **Record registry.** At startup, Fortran measures the memory layout that the compiler chose for each derived type and registers
  it with C++, which then reads arrays of that type in place, without a mirror of the type or one argument per component. Only a
  base pointer and a record count cross the language boundary per call. The field list of each type is written once and expanded
  by both languages, so the two sides cannot drift apart.

  ![The record registry](results/figures/fig4_jgx_record.png)

- **No duplicated routines.** Each ported routine exists once, as a templated C++ body that compiles for both the host and the
  device. A Fortran facade keeps the name and the interface of the original routine, so its callers do not change; it passes base
  pointers, record counts and scalars to a C bridge, which rebuilds the record sets and calls the body. The Fortran body is then
  deleted. The code remains a working CPU code after every step.
- **Views.** The same body runs on views over the Fortran array of structures on the host and over a packed structure of arrays on
  the device, where neighbouring threads read neighbouring addresses. Each Fortran array is uploaded unchanged and packed on the
  device by a kernel that follows the registered layout.
- **Backend interface.** A small interface in C (devices, memory, transfers, synchronization, device globals, and macros for
  functions and kernels) confines every vendor call to the directory of its backend. The backend is chosen when the code is
  configured, never at run time, and a CPU build contains no device code. Adding a backend costs a few files and no change to the
  Fortran code.

| where | what |
|---|---|
| `jgx/fortran/` | the Fortran side: record registration (`mod_jgx_record.f90`), device management (`mod_jgx_device.f90`) |
| `jgx/cpp/include/jgx/` | records, record sets, views, the backend interface, the device sort of each backend |
| `jgx/cpp/backends/{hip,alpaka,kokkos,openmp}/` | the backends: runtime, data packing |
| `particles/mod_runaway_evolution/` | the RE particle loop: Fortran facade, C bridge (`*_shim.cpp`), host driver, the shared physics of the GPU kernels (`runaway_evolution_folded.h`) and one launcher per backend (`*_device.<backend>.cpp`) |
| `cmake/JgxDevice.cmake`, `cmake/JgxDeviceOpenMP.cmake` | the build of the device code for each backend |

## The GPU kernel of the RE module

![One fluid step of a hybrid fluid-kinetic RE simulation](results/figures/fig1_kinetic_cycle.png)

In every kinetic step the fields are interpolated at the marker positions and the moments of the markers are accumulated on their
element; the volume-preserving (VPA) pusher then advances the markers in two half-steps, each followed by a search of the element
that contains the new position. After the last kinetic step the moments are projected on the finite-element grid and the fluid step
advances the MHD equations. The GPU kernels:

- **sort** the markers by element on the device at every kinetic step (counting sort), so that neighbouring threads read the same
  element data; the mesh data are rearranged so that the geometry of each element and the harmonics of each node are contiguous,
  and the time-interpolated field coefficients are computed once per call;
- **split the pusher** into `p_search_1` (first half-step and search), `p_field` (field evaluation and momentum update) and
  `p_search_2` (second half-step and search) to relieve the register pressure; the global search, needed only by the few markers
  whose local search fails, runs in a separate fall-back kernel; the bicubic Bézier basis is evaluated as a product of
  one-dimensional factors;
- **stage the elements in shared memory** (the LDS on AMD GPUs) in the kernels that interpolate the fields: the threads of a block
  hold the markers of very few elements, which each block copies once;
- **accumulate without atomic operations**: a stage kernel stores the weighted moments of each marker, and the accumulate kernel
  assigns one block to each element and one basis function and one or two toroidal harmonics to each thread. Each entry is written
  by one thread only and sums its markers in their sorted order, so the accumulation is deterministic.

All four backends share the physics bodies, records and bridges and differ only in how they launch the kernels, sort the markers
and pack the data. alpaka maps the HIP kernels one to one; Kokkos expresses them with teams and team scratch memory; Kokkos and
OpenMP offloading rebuild the warp vote and ballot from team memory, without changing the results. OpenMP offloading fuses
consecutive kernels wherever each thread finishes its own data before the next phase starts (8 launches per kinetic step instead
of 19), because every target region leaves the GPU idle for about 15 µs.

## Backends and versions

| backend | NVIDIA H100 (Pitagora) | AMD MI300A (Viper-GPU) |
|---|---|---|
| HIP | HIP 7.0 on CUDA 12.6 (nvcc, `sm_90`) | ROCm 7.2.4 (`gfx942`) |
| alpaka | alpaka3, commit [`3823c19`](https://github.com/alpaka-group/alpaka3/tree/3823c1956cf6b8e7b2543db545dd2966b8286f07) (3.0.0, header-only), CUDA backend | the same commit, HIP backend, ROCm 7.2.4 |
| Kokkos | Kokkos 5.2.2, CUDA + Serial, `HOPPER90`, relocatable device code, static | Kokkos 5.2.2, HIP + Serial, `AMD_GFX942_APU`, relocatable device code, static |
| OpenMP offloading | nvc++ from the NVIDIA HPC SDK 25.11 | the clang of ROCm 7.2.4 |
| host code | Intel oneAPI 2024.1, Intel MPI 2021.12.1, MKL 2024.0, HDF5 1.14.3 | Intel oneAPI 2025.3, Intel MPI 2021.17, MKL 2025.3, HDF5 2.0.0, FFTW 3.3.10 |

The CPU reference of the paper is the Fortran version of the particle loop, built with Intel oneAPI 2025.1 and Intel MPI 2021.15.
JOREK also needs a sparse direct solver (STRUMPACK here, with METIS, ParMETIS and GKlib), HDF5 and FFTW. Every code is built with
`-O3`.

## Building

JOREK builds with CMake (3.20 or newer). `CMakePresets.json` holds generic presets: `cpu` and one GPU preset per vendor and backend,

```
gpu-hip-nvidia     gpu-alpaka-nvidia     gpu-kokkos-nvidia     gpu-openmp-nvidia
gpu-hip-amd        gpu-alpaka-amd        gpu-kokkos-amd        gpu-openmp-amd
```

They use the Intel oneAPI compilers and MPI and expect `JOREK_LIBDIR` to point at the directory holding `STRUMPACK/`, `METIS/`,
`ParMETIS/` and `GKlib/`, each with an `install/` subdirectory. For a machine of your own, copy `cmake/presets/example.json` to
`CMakeUserPresets.json` in the source root (it is ignored by git) and set the library directory and the host flags there.

**1. Choose the model and the toroidal resolution.** The number of toroidal harmonics is fixed at compile time, so every `n_tor` is
its own build. The paper used model 600 with `n_period = 1` and `n_plane = 2 (n_tor - 1)`:

```bash
./util/config.sh model=600 n_tor=15 n_period=1 n_plane=28 with_vpar=.false.
```

**2. Make the backend visible.**

| backend | NVIDIA | AMD |
|---|---|---|
| HIP | CUDA (`nvcc` on `PATH`) and a HIP install with `ROCM_PATH`, `HIP_PATH` set and `HIP_PLATFORM=nvidia` | ROCm (`ROCM_PATH`) |
| alpaka | CUDA, and alpaka3 on `CMAKE_PREFIX_PATH` | ROCm, and alpaka3 on `CMAKE_PREFIX_PATH` |
| Kokkos | CUDA, and Kokkos 5 with the CUDA backend and relocatable device code on `CMAKE_PREFIX_PATH` | ROCm, and Kokkos 5 with the HIP backend and relocatable device code on `CMAKE_PREFIX_PATH` |
| OpenMP offloading | `nvc++` on `PATH` | ROCm (its `clang++` under `$ROCM_PATH/lib/llvm/bin`) |

alpaka3 is header-only:

```bash
git clone https://github.com/alpaka-group/alpaka3.git && git -C alpaka3 checkout 3823c1956cf6b8e7b2543db545dd2966b8286f07
cmake -S alpaka3 -B alpaka3-build -DCMAKE_INSTALL_PREFIX=<prefix>/alpaka && cmake --install alpaka3-build
```

Kokkos 5.2.2, as built for the paper (on AMD replace the CUDA options with `-DKokkos_ENABLE_HIP=ON -DKokkos_ARCH_AMD_GFX942_APU=ON
-DKokkos_ENABLE_HIP_RELOCATABLE_DEVICE_CODE=ON` and use ROCm's `clang++` as the compiler):

```bash
curl -sL https://github.com/kokkos/kokkos/archive/refs/tags/5.2.2.tar.gz | tar xz
cmake -S kokkos-5.2.2 -B kokkos-build -DCMAKE_CXX_COMPILER=$PWD/kokkos-5.2.2/bin/nvcc_wrapper \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX=<prefix>/kokkos \
  -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_HOPPER90=ON -DKokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE=ON
cmake --build kokkos-build -j 32 && cmake --install kokkos-build
```

**3. Configure and build.**

```bash
export JOREK_LIBDIR=/path/to/jorek/libraries
cmake --preset gpu-hip-amd                   # configure again after every config.sh
cmake --build --preset gpu-hip-amd --target kinetic_main
# executable: build/gpu-hip-amd/kinetic_main
```

The configure output reports the backend and `JGX_N_TOR`; check that it matches the `n_tor` of step 1.

**Notes per backend.**
- *OpenMP offloading* builds its device code into a shared library, `build/<preset>/libjgx_device_openmp.so`; keep it next to
  `kinetic_main` or on `LD_LIBRARY_PATH`. On NVIDIA the OpenMP runtime of nvc++ is sealed into that library. nvc++ needs a register
  cap (`-gpu=maxregcount:128`, set by the `gpu-openmp-nvidia` preset), and the link may need the `libatomic` of GCC 12 or newer
  (`-DJGX_OPENMP_EXTRA_LINK_FLAGS="-L<gcc>/lib64 -Wl,-rpath,<gcc>/lib64"`). On AMD the process must hold one OpenMP runtime only: put
  `$ROCM_PATH/lib/llvm/lib` first on `LD_LIBRARY_PATH` at run time.
- *alpaka* has no launch bounds: the register budget of the per-particle kernels is a compile option of their translation units
  (`JGX_ALPAKA_BOUND_OPTIONS`, `JGX_ALPAKA_SEARCH_OPTIONS`; the defaults follow the vendor and `n_tor`).
- *Axis search* (`JGX_AXIS_SEARCH`): a marker that the local search lost near the magnetic axis is first looked for in the elements
  its polar angle points at. It is on by default on AMD, where it was measured, and off on NVIDIA; `-DJGX_AXIS_SEARCH=ON|OFF`
  overrides it.

## Running

`kinetic_main` runs a hybrid fluid-kinetic simulation from a JOREK restart (`jorek_restart.h5`), a marker file
(`part_restart.h5`) and a namelist on standard input. Copy the `.h5` files into the run directory rather than linking them:
JOREK rewrites them in place.

```bash
export OMP_STACKSIZE=512M OMP_NUM_THREADS=<cores per MPI task>
export HSA_XNACK=0                                      # MI300A
srun -n <tasks> ./kinetic_main < jorek_namelist > logfile
```

Run one MPI task per GPU (per APU on the MI300A); the number of tasks must be a multiple of `(n_tor + 1) / 2`. The time of the
particle loop is printed in `logfile` at every fluid step ("Particle evolution loop ... block done in").

## Results

The performance results of the paper, with the data and the scripts that draw every figure, are in [results/](results/README.md).
On the JET benchmark (`n_tor` = 15), the particle loop runs up to 76x faster on four H100 nodes and up to 38x faster on four MI300A
nodes than the Fortran version on four CPU nodes. alpaka and Kokkos stay within about 10 % of HIP on both machines; OpenMP
offloading comes close to HIP on the MI300A with fused kernels, and is 2.3 to 3.2 times slower on the H100 with nvc++.

![Speedup of the four implementations over the CPU](results/figures/fig6_speedup_scans.png)

## About JOREK
The non-linear extended MHD code JOREK resolves realistic toroidal tokamak X-point geometries with a G1 continuous flux-surface aligned grid including main plasma, scrape-off layer and divertor region. It is based on robust fully implicit numerics, and includes sheath boundary conditions, resistive wall effects, two-fluid effects and neoclassical flows, kinetic particle models, and further extensions. Main physics applications are the physics and control of disruptions and edge localized modes (ELMs).

## License
JOREK is licensed under LGPLv3.0-or-later. For contributions: Sign commits with `Signed-off-by` (DCO 1.1), where DCO refers to Developer Certificate of Origin that ensures compliance with the license requirements.

## Citing JOREK
All publications using JOREK **must** cite the overview article (Nuclear Fusion 61, 065001 (2021)) and relevant prior works listed in [CITATION.cff](./CITATION.cff) and on the JOREK code website. GitHub generates BibTeX/APA.

## Community Rules
- **Forks/Renaming**: Stick to 'JOREK' or 'JOREK-fork'. Renaming fragments the community—merge upstream!
- **Share** all own developments based on the code with the community via pull requests upstream to the central repository.
- **Include the JOREK Team as co-author** in all publications referring to the most recent JOREK overview article as affiliation/footnote. At present this is "For a list of JOREK team members refer to the author list of M Hoelzl, GTA Huijsmans, FJ Artola, E Nardon, M Becoulet, N Schwarz, A Cathey, SJP Pamela et al. Nuclear Fusion 64, 112016 (2024) Doi: 10.1088/1741-4326/ad5a21".
- Contributions: Pull requests require DCO. Discuss in Issues.
- Code of Conduct: [See GOVERNANCE.md](./GOVERNANCE.md)

## Development
- Repository: [JOREK](https://github.com/iterorganization/JOREK)
- Contact: admin@jorek.eu
