# Core library port

The C++ core is `general/`, `linalg/`, `mesh/`, and `fem/` (about 410k lines).
`goport/` already solves example 1 for order-1 triangles and quadrilaterals.
This wave ports the rest of that core as pure Go. The C++ sources stay where
they are and are the specification.

External libraries that MFEM calls (hypre, PETSc, SUNDIALS, SuperLU, MUMPS,
STRUMPACK, Ginkgo, AmgX, SLEPc, SuiteSparse, CUDA, HIP, libCEED, GSLIB, PUMI)
are not reimplemented. Public entry points that exist only to call them return
an error that names the missing library. GPU kernels are implemented as the
equivalent CPU loops.

Scalar type remains `float64`. Existing signatures in `docs/ARCHITECTURE.md`
stay valid. `cmd/ex1` and `TestCenterPoisson` must still pass.

## Ownership

Each branch owns only its directories. Shared git writes use
`flock /tmp/goport-wt/git.lock`.

| Branch | Owns | C++ source |
| --- | --- | --- |
| `cursor/go-core-general-399a` | `goport/general/` | `general/` |
| `cursor/go-core-linalg-399a` | `goport/linalg/` | `linalg/` |
| `cursor/go-core-mesh-399a` | `goport/mesh/` | `mesh/` |
| `cursor/go-core-fem-discretize-399a` | `goport/fem/discretize/` | `fem/` geometry, elements, spaces, linear and bilinear forms |
| `cursor/go-core-fem-algorithms-399a` | `goport/fem/algorithms/` | `fem/` nonlinear forms, assembly extensions, estimators, transfer, TMOP, partial assembly |

`goport/fem` (the existing package) is frozen in this wave. New fem code goes
in the two subpackages and may import `goport/fem` for the order-1 Poisson
pieces already there. Do not rewrite `fem/fem.go` or `fem/element.go`.

## Acceptance

From `goport/`, `go test ./...` passes. Each branch adds tests that execute
the new numerical code, not only constructors. A method that still panics
with "not implemented" is listed in a package file `unimplemented.go` as a
string constant, and the package comment says so.
