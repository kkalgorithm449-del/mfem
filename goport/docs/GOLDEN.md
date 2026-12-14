# Golden oracle for example 1

Phase 0 records the nodal answer for the Poisson problem on
`testdata/center-quad.mesh`. The C++ tree stays as it is. This check reads
the recorded values; it does not solve the system.

## Analytic solution

The mesh is the unit square, split into four triangles that meet at the
center. Vertex order in the file is the nodal order:

| Vertex | Coordinates | Value |
| --- | --- | --- |
| 0 | (0, 0) | 0 |
| 1 | (1, 0) | 0 |
| 2 | (1, 1) | 0 |
| 3 | (0, 1) | 0 |
| 4 | (0.5, 0.5) | 1/12 |

The problem is order-1 continuous H1, `-Delta u = 1`, with `u = 0` on every
boundary attribute. Vertices 0–3 lie on the boundary, so those degrees of
freedom are 0. Vertex 4 is the only free unknown, and it is exactly `1/12`.

Each of the four triangles has area `1/4`. On each triangle,
`|grad phi_center|^2` integrates to `1`, so the assembled stiffness entry
for the center basis is `4`. The load integral of that basis is `1/3`.
Then `4 u = 1/3`, so `u = (1/3)/4 = 1/12`. This is the same counting as
`docs/ARCHITECTURE.md`.

`testdata/center-quad.sol.txt` lists one nodal value per vertex, in that
mesh order, five lines. The center line is `1/12` printed with 16
significant digits:

```text
0.08333333333333333
```

From `goport/`:

```sh
go test ./internal/golden
```

The test parses `center-quad.sol.txt`, checks vertex 4 against `1.0/12.0`
within absolute tolerance `1e-15`, and checks the four corners against `0`.
It does not run `scripts/golden-ex1.sh` and it does not need a C++ binary.

## PCG tolerance

PCG uses MFEM's squared-tolerance convention from `docs/ARCHITECTURE.md`.

`CG` and `PCG` take `rtol` and `atol` already in the squared user convention
used by example 1 (`rtol = 1e-12`, `atol = 0`). Internally MFEM calls
`SetRelTol(sqrt(rtol))` and `SetAbsTol(sqrt(atol))`. The iteration then
stops on the preconditioned energy `(B r, r)`:

```text
stop when (B r, r) <= max((B r0, r0) * rtol, atol)
```

With the solver out of iterative mode, the initial `x` is 0. `GSSmoother`
is one symmetric Gauss-Seidel sweep (forward, then backward) starting from
0. That is MFEM's default `GSSmoother(A)` as a preconditioner
(`iterative_mode == false`).

Example 1 calls `PCG(*A, M, B, X, 1, 200, 1e-12, 0.0)` with that smoother
when SuiteSparse is off. The serial makefile default is
`MFEM_USE_SUITESPARSE = NO`. A SuiteSparse build solves the same system
with UMFPACK instead, so a PCG cross-check has to be the serial build
without SuiteSparse.

`center-quad.sol.txt` is the exact nodal vector. Later phases accept a
computed center value within `1e-8`. The file check uses `1e-15` because
the file stores the analytic value.

## Regenerating a C++ reference

Build out of the source tree. Leave every object file in the build
directory.

```sh
mkdir -p /tmp/mfem-serial-build
cd /tmp/mfem-serial-build
make -f /path/to/mfem/makefile serial
make -C examples ex1
```

`make serial` configures `MFEM_USE_MPI=NO` and `MFEM_DEBUG=NO`, then builds
the library. Invoking the repository makefile from the empty directory
keeps `config/`, `libmfem.a`, and `examples/ex1` under
`/tmp/mfem-serial-build`.

Stock `examples/ex1` uniform-refines until `NE` is at most 50000. The loop
in section 4 of `examples/ex1.cpp` is unconditional, and the example has no
flag that sets the level count:

```cpp
int ref_levels =
   (int)floor(log(50000./mesh.GetNE())/log(2.)/dim);
for (int l = 0; l < ref_levels; l++)
{
   mesh.UniformRefinement();
}
```

`ref_levels` is the largest integer for which the refined mesh still has
at most 50000 elements. Each level multiplies `NE` by `2^dim`. On
`center-quad.mesh`, `NE` starts at 4 and `dim` is 2, so `ref_levels` is 6
and the solved mesh has `4 * 4^6 = 16384` elements. One more level would
be 65536 elements. That run solves the refined mesh.

A reference for the unrefined 5-vertex mesh must not use that refinement
loop. Build a throwaway copy of the example with `ref_levels` fixed at 0,
or skip the loop, and leave `examples/ex1.cpp` unchanged in the repository.
`scripts/golden-ex1.sh` only prints the analytic expectation. If `$1` is an
already-built ex1 path, the script explains that the binary will not by
itself disable refinement. It does not execute the binary. If the path is
missing, it still writes the analytic note to stdout and exits 0.

After the loop is removed, run from a scratch directory so `refined.mesh`
and `sol.gf` stay out of the source tree:

```sh
/tmp/mfem-serial-build/examples/ex1 \
  -m /path/to/goport/testdata/center-quad.mesh -o 1 -no-vis
```

Example 1 writes `sol.gf` with `GridFunction::Save` at precision 8: a
finite-element space header, a blank line, then the nodal values.
`center-quad.sol.txt` is a different file: five plain lines in mesh vertex
order, with the center value at 16 significant digits. Compare the nodal
degrees of freedom with that file. The corners are 0 and the center is
`1/12`.

## Serial C++ build on this branch

A serial build was attempted outside the worktree and completed. The
commands were:

```sh
mkdir -p /tmp/mfem-serial-build
cd /tmp/mfem-serial-build
make -f /tmp/goport-wt/phase0/makefile serial -j4
make -C /tmp/mfem-serial-build/examples ex1 -j4
```

`make serial` configured `MFEM_USE_MPI=NO` and `MFEM_DEBUG=NO`. The
compiler was g++ 13.3.0 with `-O3 -std=c++17`. The library archive step
ended at `ranlib libmfem.a`, and example 1 linked as:

```text
g++  -O3 -std=c++17 -I..  /tmp/goport-wt/phase0/examples/ex1.cpp -o ex1 -L.. -lmfem -lrt
```

The overall status was 0. Products, left in the build directory:

- `/tmp/mfem-serial-build/libmfem.a`
- `/tmp/mfem-serial-build/examples/ex1`

No object file was copied into the worktree, and the C++ sources were
left unchanged. This binary was not executed. `center-quad.sol.txt` is
`strconv.FormatFloat(1.0/12.0, 'g', 16, 64)`, which parses back to the
same `float64` as `1.0/12.0`. It was not taken from `sol.gf`. Stock ex1
would still refine the mesh before solving, so its `sol.gf` is the wrong
reference for the five-vertex problem until that loop is removed.
