# goport API contract

This is the public API for the first five phases. Implementations may add
unexported helpers and extra exported functions. They must not change the
names, parameters, or result types of the signatures below.

Scalar type is `float64`. Geometry type ids match MFEM `Geometry::Type`.

Reference elements match MFEM:

- Segment: `[0, 1]`
- Triangle: vertices `(0,0), (1,0), (0,1)`. Area of the reference element is `1/2`.
- Square: `[0,1] x [0,1]`. Vertices in order `(0,0), (1,0), (1,1), (0,1)`.
- Tetrahedron: `(0,0,0), (1,0,0), (0,1,0), (0,0,1)`.
- Cube: `[0,1]^3`.

Mesh vertex ids in an element are local nodes in that same order. Do not
reorder them.

## Numeric acceptance

On `testdata/center-quad.mesh`, order-1 H1, `-Delta u = 1`, `u = 0` on every
boundary attribute, the center unknown is exactly `1/12`.

Derivation, each of the four triangles: area `1/4`, `|grad phi_center|^2`
integrates to `1`, so the stiffness entry is `4`. The load integral of the
center basis is `1/3`. `u = (1/3)/4 = 1/12`.

PCG must follow MFEM's free-function convention. `CG` and `PCG` take `rtol`
and `atol` already in the "squared" user convention used by `ex1`
(`rtol = 1e-12`). Internally MFEM does `SetRelTol(sqrt(rtol))` and then stops
when the preconditioned energy `(B r, r)` drops by that `rtol` factor:

```text
stop when (B r, r) <= max((B r0, r0) * rtol, atol)
```

with the initial `x` set to 0 when the solver is not in iterative mode.
`GSSmoother` is one symmetric Gauss-Seidel sweep (forward, then backward)
starting from 0. That is MFEM's default `GSSmoother(A)` used as a
preconditioner (`iterative_mode == false`).

## general

CSR connectivity table, the same build protocol as MFEM `Table`.

```go
package general

// Ready is true once this package implements the contract.
var Ready bool

type Table struct {
    I []int // row pointers, length Size+1 after the table is built
    J []int // column indices
}

func NewTable() *Table
func (t *Table) Size() int
func (t *Table) RowSize(i int) int
func (t *Table) Row(i int) []int // alias of J[I[i]:I[i+1]]; invalidated by later mutation

// Build protocol. MakeI sets Size to nrows and I to a zero slice of length nrows.
// AddAColumnInRow / AddColumnsInRow count connections. MakeJ allocates J and
// turns I into an exclusive prefix (I[0] == 0, I[nrows] == nnz) while leaving
// a cursor in each row. AddConnection appends a column. ShiftUpI restores I
// so that it is a CSR row pointer again.
func (t *Table) MakeI(nrows int)
func (t *Table) AddAColumnInRow(r int)
func (t *Table) AddColumnsInRow(r, ncol int)
func (t *Table) MakeJ()
func (t *Table) AddConnection(r, c int)
func (t *Table) ShiftUpI()

// Finalize drops columns equal to -1 and compacts the rows, matching MFEM
// Table::Finalize. It does not sort. It is idempotent when no entry is -1.
func (t *Table) Finalize()

// SortRows sorts each row into ascending column order. It does not drop
// duplicates. Call it only after ShiftUpI or an equivalent finished CSR.
func (t *Table) SortRows()

// MakeFromPairs builds a table whose row r contains every cols[k] with
// rows[k] == r, sorted and with duplicates removed.
func MakeFromPairs(nrows int, rows, cols []int) *Table

// PairHash maps an unordered vertex pair to an integer id.
// Keys are stored with the smaller vertex first.
type PairHash struct{}

func NewPairHash(capacity int) *PairHash
func (h *PairHash) Get(a, b int) (id int, ok bool)
func (h *PairHash) Set(a, b, id int)

func MaxInt(a []int) int          // 0 on empty
func UniqueSorted(a []int) []int  // returns a new slice
```

`Row` on an unfinished table may panic. Tests must cover the build protocol
(counts, then cursors, then `ShiftUpI`), `Finalize` removal of `-1`,
`SortRows`, `MakeFromPairs` dedup, and `PairHash` growth past the initial
capacity.

The build protocol matches MFEM `Table`:

- `MakeI(nrows)` sets the row count and zeroes `I` with length `nrows+1`.
- `AddAColumnInRow(r)` increments the counter stored in `I[r]`.
- `MakeJ` turns those counters into write cursors and allocates `J`. After it
  returns, `I[i]` is the next slot for row `i`, and `I[nrows]` is the total
  number of connections.
- `AddConnection(r, c)` writes `c` at `J[I[r]]` and increments `I[r]`.
- `ShiftUpI` moves those advanced cursors up by one index so `I` becomes a
  standard CSR row pointer with `I[0] == 0`.

## linalg

```go
package linalg

var Ready bool

type Vector struct {
    Data []float64
}

func NewVector(n int) *Vector // zero filled
func (v *Vector) Size() int
func (v *Vector) At(i int) float64
func (v *Vector) Set(i int, x float64)
func (v *Vector) SetAll(x float64)
func (v *Vector) Scale(a float64)
func (v *Vector) Dot(other *Vector) float64
func (v *Vector) Norml2() float64
func (v *Vector) Add(alpha float64, other *Vector) // v += alpha * other
func (v *Vector) Copy() *Vector

type Operator interface {
    Height() int
    Width() int
    Mult(x, y *Vector) // y = A x, y is overwritten
}

type Solver interface {
    Operator
    SetOperator(op Operator)
}

// DenseMatrix is column-major, index (i,j) at Data[i+j*Height].
type DenseMatrix struct {
    Data          []float64
    Height, Width int
}

func NewDenseMatrix(h, w int) *DenseMatrix
func (m *DenseMatrix) At(i, j int) float64
func (m *DenseMatrix) Set(i, j int, v float64)
func (m *DenseMatrix) Add(i, j int, v float64)

const (
    DiagZero = 0
    DiagOne  = 1
    DiagKeep = 2
)

type SparseMatrix struct {
    I, J []int
    Data []float64
    // unexported assembly state is allowed
}

func NewSparseMatrix(height, width int) *SparseMatrix
func (m *SparseMatrix) Height() int
func (m *SparseMatrix) Width() int
func (m *SparseMatrix) Add(i, j int, v float64)
func (m *SparseMatrix) Finalize()
func (m *SparseMatrix) At(i, j int) float64
func (m *SparseMatrix) Mult(x, y *Vector)
func (m *SparseMatrix) AddSubMatrix(rows, cols []int, sub *DenseMatrix)
func (m *SparseMatrix) GaussSeidelForward(x, y *Vector)
func (m *SparseMatrix) GaussSeidelBackward(x, y *Vector)

// EliminateEssentialBC enforces x[ess] by symmetric elimination.
// Diagonal policy is DiagOne. For every i in ess and every j not in ess:
//
//	b[j] -= A[j,i] * x[i]
//
// then row i and column i are cleared, A[i,i] = 1, and b[i] = x[i].
func (m *SparseMatrix) EliminateEssentialBC(ess []int, x, b *Vector)

// CG and PCG use the MFEM free-function tolerance convention documented above.
// printIter is accepted and may be ignored. They return the iteration count
// and whether the stop test passed.
func CG(A Operator, b, x *Vector, printIter, maxIter int, rtol, atol float64) (iters int, converged bool)
func PCG(A Operator, prec Solver, b, x *Vector, printIter, maxIter int, rtol, atol float64) (iters int, converged bool)

// GSSmoother is one symmetric Gauss-Seidel sweep from y = 0.
type GSSmoother struct{}

func NewGSSmoother(m *SparseMatrix) *GSSmoother
func (g *GSSmoother) Height() int
func (g *GSSmoother) Width() int
func (g *GSSmoother) SetOperator(op Operator)
func (g *GSSmoother) Mult(x, y *Vector)
```

`Mult` and the smoothers require `Finalize`. `Add` after `Finalize` is
unspecified. `AddSubMatrix` accumulates `sub` into the intersections
`(rows[a], cols[b])`.

Required tests:

- A 2 by 2 SPD dense-as-sparse system solved by `PCG` with `GSSmoother`
  matches the direct solution within `1e-8`.
- `EliminateEssentialBC` on a matrix with a known column contribution updates
  `b` and leaves a unit diagonal.

No third-party modules. Invert small element matrices with plain Go if a
later caller needs it; example 1 does not.

## mesh

MFEM mesh v1.0 only. Section order in the files we read is `dimension`,
`elements`, `boundary`, `vertices`.

Element and boundary lines are:

```text
attribute geometry v0 v1 ...
```

Geometry ids: point 0, segment 1, triangle 2, square 3, tetrahedron 4, cube 5.

The integer between the vertex count and the coordinates is the coordinate
dimension (`space` in the file). Extra coordinates beyond `Dim` are 0.

```go
package mesh

var Ready bool

type Geom int

const (
    Invalid     Geom = -1
    Point       Geom = 0
    Segment     Geom = 1
    Triangle    Geom = 2
    Square      Geom = 3
    Tetrahedron Geom = 4
    Cube        Geom = 5
)

type Mesh struct {
    Dim      int
    Vertices [][3]float64

    ElemGeom  []Geom
    ElemAttr  []int
    ElemVerts [][]int

    BdrGeom  []Geom
    BdrAttr  []int
    BdrVerts [][]int
}

func ReadMesh(r io.Reader) (*Mesh, error)
func ReadMeshFile(path string) (*Mesh, error)
func (m *Mesh) Write(w io.Writer) error

func (m *Mesh) Dimension() int
func (m *Mesh) NE() int
func (m *Mesh) NV() int
func (m *Mesh) NBE() int

// BdrAttributes returns sorted unique boundary attributes, ascending.
func (m *Mesh) BdrAttributes() []int

// MaxBdrAttribute returns 0 when there is no boundary.
func (m *Mesh) MaxBdrAttribute() int

// MarkExternalBoundaries sets marker[attr-1] = 1 for every boundary attribute.
// marker's length is MaxBdrAttribute. On a serial mesh every boundary element
// is external.
func (m *Mesh) MarkExternalBoundaries(marker []int)

// UniformRefinement splits each triangle into 4 triangles and each square
// into 4 squares, inserting shared edge midpoints. Square refinement also
// inserts one center vertex per element. Attributes are copied to children.
// Segment boundary elements are split at their midpoint.
func (m *Mesh) UniformRefinement() error
```

Required tests, using repository meshes:

- `../../data/star.mesh` has dimension 2, 20 squares, 31 vertices, 20 boundary
  segments. One uniform refinement yields 80 squares.
- `../testdata/center-quad.mesh` has 4 triangles and 5 vertices. One uniform
  refinement yields 16 triangles. Vertex count increases by one per original
  edge (8 new vertices, 13 total).
- `Write` then `ReadMesh` preserves element count, vertex count, and the first
  vertex coordinates within `1e-12`.

NURBS, nonconforming meshes, and file formats other than mesh v1.0 are out of
scope. Return an error for those inputs.

## fem

Order-1 continuous Lagrange elements on triangles and squares. Vertex dof `i`
is mesh vertex `i`. `TrueVSize` equals `NV` for this subset.

Reference shapes:

Triangle:

```text
phi0 = 1 - x - y    grad = (-1, -1)
phi1 = x            grad = ( 1,  0)
phi2 = y            grad = ( 0,  1)
```

Square, node order `(0,0), (1,0), (1,1), (0,1)`:

```text
phi0 = (1-x)(1-y)
phi1 = x(1-y)
phi2 = xy
phi3 = (1-x)y
```

Physical gradient is `J^{-T} grad_ref`, with `J` the Jacobian of
`x(xi) = sum phi_i(xi) * vertex_i`. The integration weight is `det(J)`.

Quadrature that is enough for this milestone:

- Triangle, affine linears: one point `(1/3, 1/3)`, reference weight `1/2`.
- Square: tensor Gauss-Legendre of 2 points. One-dimensional nodes are
  `1/2 ± 1/(2*sqrt(3))`, one-dimensional weights are `1/2`.

```go
package fem

var Ready bool

type FiniteElementSpace struct{}

func NewH1Space(m *mesh.Mesh, order int) (*FiniteElementSpace, error)
func (fs *FiniteElementSpace) Mesh() *mesh.Mesh
func (fs *FiniteElementSpace) TrueVSize() int

// EssentialTrueDofs returns sorted unique vertex dofs that lie on a boundary
// element whose attribute a has essBdr[a-1] != 0.
func (fs *FiniteElementSpace) EssentialTrueDofs(essBdr []int) []int

type GridFunction struct {
    V *linalg.Vector
}

func NewGridFunction(fs *FiniteElementSpace) *GridFunction
func (g *GridFunction) SetAll(v float64)
func (g *GridFunction) Space() *FiniteElementSpace

type LinearForm struct{}

func NewLinearForm(fs *FiniteElementSpace) *LinearForm
func (lf *LinearForm) AddDomainLF(coef float64)
func (lf *LinearForm) Assemble()
func (lf *LinearForm) Vector() *linalg.Vector

type BilinearForm struct{}

func NewBilinearForm(fs *FiniteElementSpace) *BilinearForm
func (bf *BilinearForm) AddDiffusion(coef float64)
func (bf *BilinearForm) Assemble()
func (bf *BilinearForm) Matrix() *linalg.SparseMatrix

// FormLinearSystem assembles if needed, copies x and b, eliminates ess dofs
// with linalg DiagOne, and returns the eliminated system. x on entry holds
// the essential values (zero in example 1).
func (bf *BilinearForm) FormLinearSystem(ess []int, x *GridFunction, b *LinearForm) (A *linalg.SparseMatrix, X, B *linalg.Vector)

func (bf *BilinearForm) RecoverFEMSolution(X *linalg.Vector, b *LinearForm, x *GridFunction)
```

`NewH1Space` returns an error if `order != 1` or the mesh contains an element
other than a triangle or a square.

Required test: solve example 1 on `../testdata/center-quad.mesh` with no
refinement. Boundary dofs are 0. The center dof is within `1e-8` of `1/12`.
If `mesh.Ready` or `linalg.Ready` is false, skip this test.

## cmd/ex1

Flags, subset of MFEM example 1:

```text
-m   mesh path, default ../data/star.mesh when run from examples; here default testdata/star is not assumed
-o   order, default 1
-no-vis
-vis
```

Behavior:

1. Read the mesh.
2. Uniformly refine while the next refinement would keep `NE <= 50000`. The
   level count is `floor(log(50000/NE) / log(2) / dim)`, same formula as
   example 1. Refinement of 0 levels is allowed.
3. Build an order `-o` H1 space. Only order 1 is supported; other orders exit
   non-zero with a message.
4. Mark every external boundary attribute essential.
5. Assemble domain load `1` and diffusion coefficient `1`.
6. Solve with `PCG` and `GSSmoother`, `printIter = 1`, `maxIter = 200`,
   `rtol = 1e-12`, `atol = 0`.
7. Print two lines containing the true unknown count and the system height,
   using the MFEM phrases `Number of finite element unknowns:` and
   `Size of linear system:`.
8. `-vis` is accepted and does not open a socket. Default is no visualization.

Exit 0 on success. Exit non-zero if a phase is still a stub (`fem.Ready` is
false) or the solve does not converge.
