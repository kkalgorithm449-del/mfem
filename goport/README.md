# goport

Serial, CPU-only Go port of a usable MFEM subset. The C++ library in the
repository root is unchanged.

This tree starts as a signed API contract. Phase branches replace the stub
bodies in the package they own. Exported signatures in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) stay stable so the branches can
be merged.

First milestone: `goport/cmd/ex1` solves the Poisson problem in MFEM example 1
for order-1 H1 elements on triangles and quads, without MPI, GPU, partial
assembly, or static condensation.

```text
go test ./...
go run ./cmd/ex1 -m testdata/center-quad.mesh -o 1 -no-vis
```

Run those commands from this directory.
