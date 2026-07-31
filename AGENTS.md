# AGENTS.md

## Cursor Cloud specific instructions

MFEM is a headless C++ finite element **library** (see `README.md`, `INSTALL`). There is no
server or GUI to run — "running the app" means building `libmfem.a` and running the
examples/miniapps/tests against the bundled meshes in `data/`. Standard build/test targets are
documented in `INSTALL` and `make help`; only the non-obvious, environment-specific notes are
captured below.

### Toolchain already provisioned by the update script
`g++`, `make`, `cmake`, OpenMPI (`mpicxx`/`mpirun`), and `astyle` 3.1 are installed. The serial
build needs only a C++17 compiler; the parallel build additionally needs MPI + hypre + METIS.

### Serial build / test / lint (in-source, no external deps)
- Build library: `make serial -j$(nproc)` → produces `/workspace/libmfem.a`.
- Quick smoke test: `make check` (builds and runs `examples/ex1`).
- Unit tests: `make unittest` (builds), then `tests/unit/unit_tests` (Catch2; supports tag
  filters like `./unit_tests "[Array]"`). Full serial run ≈ 379 cases.
- Lint / code style: `make style` — requires **astyle exactly 3.1** (the target rejects other
  versions). It also fails on any `std::cout`/`std::cerr` usage.

### Parallel build (CMake, out-of-source in `/workspace/build`, gitignored)
Two gotchas make the parallel CMake build non-obvious here:
- The default `/usr/bin/c++` is **Clang**, which cannot link `-lstdc++` on this image, so CMake's
  compiler test fails. You MUST point CMake at the MPI wrappers (which wrap `g++`):
  `-DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc`.
- hypre/METIS are not preinstalled. Use `-DMFEM_FETCH_TPLS=YES` to auto-clone+build them into
  `build/fetch/` (needs network; takes several minutes).

Full command:
```
mkdir -p build && cd build
cmake .. -DMFEM_USE_MPI=YES -DMFEM_FETCH_TPLS=YES -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc
make -j$(nproc)          # builds libmfem.a with MPI
make check               # builds+runs ex1p on 4 ranks
```

### Non-obvious notes
- In the CMake build, `examples/` and `miniapps/` are `EXCLUDE_FROM_ALL` (enable with
  `-DMFEM_ENABLE_EXAMPLES=YES` / `-DMFEM_ENABLE_MINIAPPS=YES`, or build a specific target like
  `make ex1p`). Consequently a bare `ctest` reports failures such as `nurbs_ex1p_*` /
  `performance_ex1p_*` simply because those executables were never built — these are not real
  test failures. Run a specific test, e.g. `ctest -R '^ex1p_np=4$'`.
- Build artifacts (`/workspace/libmfem.a`, `/workspace/build/`, `tests/unit/unit_tests`, example
  binaries) are gitignored and persist in the VM snapshot. The startup update script does **not**
  build, so after pulling new source you must rebuild (`make serial -j$(nproc)` and/or rerun the
  CMake `make` above) for changes to take effect.
- Running MPI examples directly may need `mpirun --oversubscribe -np 4 ...` on this 4-core VM.
