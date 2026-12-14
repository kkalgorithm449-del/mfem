# Nodal reference for the unrefined center quad

The unrefined center-quad oracle is `1/12`.

`testdata/center-quad.mesh` is the unit square split into four triangles that
meet at the center. The problem is order-1 continuous H1, `-Delta u = 1`,
with `u = 0` on the boundary. Vertices 0–3 are the corners `(0,0)`, `(1,0)`,
`(1,1)`, and `(0,1)`, so those degrees of freedom are 0. Vertex 4 is
`(0.5, 0.5)`, the only free unknown, and it is exactly `1/12`.

Each triangle has area `1/4`. On each triangle, `|grad phi_center|^2`
integrates to `1`, so the assembled stiffness entry for the center basis is
`4`. The load integral of that basis is `1/3`. Then `4 u = 1/3`, so
`u = 1/12`.

`testdata/center-quad.sol.txt` stores that vector as five lines, in mesh
vertex order: four zeros, then `1/12`. From `goport/`:

```sh
go test ./internal/reference
```

`internal/reference` parses that file and checks vertex 4 against `1.0/12.0`
within absolute tolerance `1e-15`. The package uses the standard library
only. It does not import `fem` or `discretize`, and it does not solve a
system, so the check stays valid while those packages change.

## Stock example 1 is not this reference

`examples/ex1` refines until the element count is at most 50000. The loop in
section 4 of `examples/ex1.cpp` is unconditional, and the example has no flag
that sets the level count:

```cpp
int ref_levels =
   (int)floor(log(50000./mesh.GetNE())/log(2.)/dim);
for (int l = 0; l < ref_levels; l++)
{
   mesh.UniformRefinement();
}
```

`ref_levels` is the largest integer for which the refined mesh still has at
most 50000 elements. Each level multiplies `NE` by `2^dim`. On
`center-quad.mesh`, `NE` starts at 4 and `dim` is 2, so `ref_levels` is 6
and the solved mesh has `4 * 4^6 = 16384` elements. One more level would be
65536 elements. That run solves the refined mesh. It is not the unrefined
five-vertex reference. Do not run stock `examples/ex1` as the unrefined
oracle.

## Later comparisons

A later comparison with MFEM has to use the same refinement count, including
zero for this unrefined mesh. It also has to use the same inline-mesh Hilbert
order as MFEM.

`Mesh::MakeCartesian2D` and `Mesh::MakeCartesian3D` default `sfc_ordering` to
true. Quadrilaterals are ordered by `NCMesh::GridSfcOrdering2D`. Hexahedra are
ordered by `NCMesh::GridSfcOrdering3D`. Those functions build a generalized
Hilbert curve (`HilbertSfc2D` / `HilbertSfc3D` in `mesh/ncmesh.cpp`). Passing
`sfc_ordering = false` selects lexicographic element order, which is a
different mesh. Vertex coordinates are still laid down in lexicographic
order; the Hilbert curve is the element order. Triangles and tetrahedra in
those constructors stay lexicographic. The Hilbert order applies to quads
and hexes.

## Throwaway unrefined solve

`/tmp/mfem-serial-build/libmfem.a` and
`/tmp/mfem-serial-build/examples/ex1` were already present. Stock `ex1` was
not executed.

A throwaway program under `/tmp` (not in the repository) links that library,
reads `goport/testdata/center-quad.mesh`, and does not call
`UniformRefinement`. It builds an order-1 H1 space, marks external boundary
attributes essential with `Mesh::MarkExternalBoundaries` (the same call as
`examples/ex1`), assembles diffusion coefficient 1 and domain load 1, and
solves with `GSSmoother` and PCG at the example-1 tolerances `rtol = 1e-12`
and `atol = 0`. The source and the binary stayed in `/tmp`.

```sh
g++ -O3 -std=c++17 -I/tmp/mfem-serial-build \
  /tmp/unrefined-center-quad.cpp -o /tmp/unrefined-center-quad \
  -L/tmp/mfem-serial-build -lmfem -lrt
/tmp/unrefined-center-quad \
  /tmp/goport-wt/ci-reference/goport/testdata/center-quad.mesh
```

The program exited 0 and printed:

```text
mesh /tmp/goport-wt/ci-reference/goport/testdata/center-quad.mesh
NE 4
NV 5
dim 2
refinements 0
unknowns 5
ess_tdofs 4
system_size 5
converged 1
iterations 1
center_vertex 4
center_ldof 4
center_dof 0.083333333333333329
analytic_1_12 0.083333333333333329
abs_err 0
nodal
0 0 0 0
1 0 1 0
2 0 1 1
3 0 0 1
4 0.083333333333333329 0.5 0.5
```

`NE 4` and `refinements 0` are the unrefined mesh. `ess_tdofs 4` is the four
boundary vertices. `system_size 5` is the full true-dof operator:
`BilinearForm::FormLinearSystem` eliminates essential rows in place and does
not shrink the matrix. The center degree of freedom is vertex 4. The printed
`center_dof` is `0.083333333333333329`, the same `float64` as `1.0/12.0`
(`abs_err 0`).
