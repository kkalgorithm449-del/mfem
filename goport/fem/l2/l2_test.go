// Copyright (c) 2010-2025, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

package l2

import (
	"math"
	"path/filepath"
	"runtime"
	"testing"

	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

func TestShapesAndSizes(t *testing.T) {
	ref := referenceTriangle()
	s0, err := NewSpace(ref, 0)
	if err != nil {
		t.Fatal(err)
	}
	if s0.TrueVSize() != 1 {
		t.Fatalf("order 0 TrueVSize = %d, want 1", s0.TrueVSize())
	}
	phi := s0.Shape(0.3, 0.4)
	if len(phi) != 1 || phi[0] != 1 {
		t.Fatalf("order 0 shape = %v, want [1]", phi)
	}

	s1, err := NewSpace(ref, 1)
	if err != nil {
		t.Fatal(err)
	}
	if s1.TrueVSize() != 3 {
		t.Fatalf("order 1 TrueVSize = %d, want 3", s1.TrueVSize())
	}
	nodes := [][2]float64{{0, 0}, {1, 0}, {0, 1}}
	for i, n := range nodes {
		phi = s1.Shape(n[0], n[1])
		if len(phi) != 3 {
			t.Fatalf("order 1 shape len %d", len(phi))
		}
		for j, v := range phi {
			want := 0.0
			if i == j {
				want = 1
			}
			if v != want {
				t.Fatalf("Shape(%v)[%d] = %v, want %v", n, j, v, want)
			}
		}
	}

	pair := twoTriangles()
	s0, err = NewSpace(pair, 0)
	if err != nil {
		t.Fatal(err)
	}
	if s0.TrueVSize() != pair.NE() {
		t.Fatalf("order 0 TrueVSize = %d, want NE %d", s0.TrueVSize(), pair.NE())
	}
	s1, err = NewSpace(pair, 1)
	if err != nil {
		t.Fatal(err)
	}
	if s1.TrueVSize() != 3*pair.NE() {
		t.Fatalf("order 1 TrueVSize = %d, want %d", s1.TrueVSize(), 3*pair.NE())
	}
	d0 := s1.ElementDofs(0)
	d1 := s1.ElementDofs(1)
	if !sameInts(d0, []int{0, 1, 2}) || !sameInts(d1, []int{3, 4, 5}) {
		t.Fatalf("dofs = %v %v, want disjoint {0,1,2} and {3,4,5}", d0, d1)
	}
}

func TestReferenceTriangleMass(t *testing.T) {
	s0, err := NewSpace(referenceTriangle(), 0)
	if err != nil {
		t.Fatal(err)
	}
	m0, err := AssembleMass(s0)
	if err != nil {
		t.Fatal(err)
	}
	// The reference triangle (0,0), (1,0), (0,1) has area 1/2.
	if m0.Height() != 1 || m0.At(0, 0) != 0.5 {
		t.Fatalf("order 0 mass entry = %v (height %d), want 1/2", m0.At(0, 0), m0.Height())
	}

	s1, err := NewSpace(referenceTriangle(), 1)
	if err != nil {
		t.Fatal(err)
	}
	m1, err := AssembleMass(s1)
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for i := 0; i < m1.Height(); i++ {
		for j := 0; j < m1.Width(); j++ {
			sum += m1.At(i, j)
		}
	}
	if sum != 0.5 {
		t.Fatalf("order 1 mass sum = %v, want 1/2", sum)
	}
	if m1.At(0, 0) != 1.0/12.0 || m1.At(0, 1) != 1.0/24.0 {
		t.Fatalf("order 1 mass entries M00=%v M01=%v, want 1/12 and 1/24", m1.At(0, 0), m1.At(0, 1))
	}
}

func TestUpwindTwoTriangles(t *testing.T) {
	// Triangles (0,0)-(1,0)-(0,1) and (1,0)-(1,1)-(0,1) share (1,0)-(0,1).
	// The midpoint of that edge is (0.5, 0.5).
	pair := twoTriangles()
	beta := Velocity{X: 1, Y: 0}

	s0, err := NewSpace(pair, 0)
	if err != nil {
		t.Fatal(err)
	}
	// No boundary term: the matrix is only the interior upwind face.
	k, err := assembleAdvection(s0, beta, false)
	if err != nil {
		t.Fatal(err)
	}
	// Element 0 is upwind. β·n on the shared edge, with n the outward
	// normal from element 0, equals +1, so the numerical flux is element 0's
	// value. The downwind row (element 1) stores +1 in column 0 and -1 on
	// its own unknown. Element 0's row stays 0.
	if k.At(1, 0) == 0 {
		t.Fatal("interior face contribution is zero")
	}
	if k.At(1, 0) != 1 || k.At(1, 1) != -1 || k.At(0, 0) != 0 || k.At(0, 1) != 0 {
		t.Fatalf("order 0 interior matrix = [%v %v; %v %v], want [0 0; 1 -1]",
			k.At(0, 0), k.At(0, 1), k.At(1, 0), k.At(1, 1))
	}
	// β = (1, 0) is divergence-free, so the volume term on a constant is 0.
	// With no boundary, the interior upwind face writes +∫(β·n) into the
	// upwind column and -∫(β·n) into the downwind column of the downwind
	// row. Those cancel, so every row of K sums to 0 and a constant state
	// has zero advection residual.
	assertRowSums(t, k, []float64{0, 0})

	// Reversing the velocity makes element 1 the upwind side.
	flip, err := assembleAdvection(s0, Velocity{X: -1, Y: 0}, false)
	if err != nil {
		t.Fatal(err)
	}
	if flip.At(0, 1) != 1 || flip.At(0, 0) != -1 || flip.At(1, 0) != 0 || flip.At(1, 1) != 0 {
		t.Fatalf("reversed velocity matrix = [%v %v; %v %v], want [-1 1; 0 0]",
			flip.At(0, 0), flip.At(0, 1), flip.At(1, 0), flip.At(1, 1))
	}
	assertRowSums(t, flip, []float64{0, 0})

	// Inflow is β·n_outward < 0. The boundary value is 0, so the left edge
	// of element 0 (outward normal (-1, 0), length 1) adds -1 to that row.
	// Element 1's boundary edges are outflow or tangential, so its row sum
	// stays 0. The face coupling K[1][0] is unchanged.
	full, err := AssembleAdvection(s0, beta)
	if err != nil {
		t.Fatal(err)
	}
	if full.At(0, 0) != -1 || full.At(0, 1) != 0 || full.At(1, 0) != 1 || full.At(1, 1) != -1 {
		t.Fatalf("order 0 with inflow = [%v %v; %v %v], want [-1 0; 1 -1]",
			full.At(0, 0), full.At(0, 1), full.At(1, 0), full.At(1, 1))
	}
	assertRowSums(t, full, []float64{-1, 0})

	s1, err := NewSpace(pair, 1)
	if err != nil {
		t.Fatal(err)
	}
	k1, err := assembleAdvection(s1, beta, false)
	if err != nil {
		t.Fatal(err)
	}
	// Same upwind direction at order 1: the hat at (1,0) on element 0
	// (dof 1) feeds the matching hat on element 1 (dof 3) with weight 1/3,
	// and element 0 does not depend on element 1.
	if k1.At(3, 1) == 0 {
		t.Fatal("order 1 interior face contribution is zero")
	}
	if k1.At(3, 1) != 1.0/3.0 || k1.At(1, 3) != 0 {
		t.Fatalf("order 1 face entries K[3][1]=%v K[1][3]=%v, want 1/3 and 0", k1.At(3, 1), k1.At(1, 3))
	}
	assertRowSums(t, k1, []float64{0, 0, 0, 0, 0, 0})

	full1, err := AssembleAdvection(s1, beta)
	if err != nil {
		t.Fatal(err)
	}
	// Volume term on the reference element: K[0][1] = -(β·∇φ_1) ∫φ_0 = -1/6.
	// The inflow edge is not incident to dof 1, so this entry is pure volume.
	if full1.At(0, 1) != -1.0/6.0 {
		t.Fatalf("order 1 volume entry K[0][1] = %v, want -1/6", full1.At(0, 1))
	}
	if full1.At(3, 1) != 1.0/3.0 {
		t.Fatalf("order 1 upwind coupling K[3][1] = %v, want 1/3", full1.At(3, 1))
	}
	// Inflow boundary value 0 on x=0. Endpoint dofs of that edge each pick
	// up ∫(β·n) φ ds = -1/2. The other rows still sum to 0.
	assertRowSums(t, full1, []float64{-0.5, 0, -0.5, 0, 0, 0})
}

func TestCenterQuadUpwind(t *testing.T) {
	m, err := mesh.ReadMeshFile(testdata("center-quad.mesh"))
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewSpace(m, 0)
	if err != nil {
		t.Fatal(err)
	}
	if s.TrueVSize() != 4 {
		t.Fatalf("TrueVSize = %d, want 4", s.TrueVSize())
	}
	beta := Velocity{X: 1, Y: 0}
	interior, err := assembleAdvection(s, beta, false)
	if err != nil {
		t.Fatal(err)
	}
	// Elements 0 and 1 share (1,0)-(0.5,0.5). Element 0 is upwind for β=(1,0),
	// and ∫ β·n ds on that edge is 1/2.
	if interior.At(1, 0) != 0.5 || interior.At(0, 1) != 0 {
		t.Fatalf("center-quad face K[1][0]=%v K[0][1]=%v, want 1/2 and 0", interior.At(1, 0), interior.At(0, 1))
	}
	assertRowSums(t, interior, []float64{0, 0, 0, 0})

	full, err := AssembleAdvection(s, beta)
	if err != nil {
		t.Fatal(err)
	}
	// The only inflow edge is x=0, owned by element 3, with ∫ β·n ds = -1.
	assertRowSums(t, full, []float64{0, 0, 0, -1})
	if full.At(1, 0) != 0.5 {
		t.Fatalf("face coupling changed to %v", full.At(1, 0))
	}

	s1, err := NewSpace(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	if s1.TrueVSize() != 12 {
		t.Fatalf("order 1 TrueVSize = %d, want 12", s1.TrueVSize())
	}
}

func TestNonTriangleRejected(t *testing.T) {
	m := &mesh.Mesh{
		Dim:       2,
		Vertices:  [][3]float64{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
		ElemGeom:  []mesh.Geom{mesh.Square},
		ElemVerts: [][]int{{0, 1, 2, 3}},
	}
	if _, err := NewSpace(m, 1); err == nil {
		t.Fatal("square element was accepted")
	}
	if _, err := NewSpace(referenceTriangle(), 2); err == nil {
		t.Fatal("order 2 was accepted")
	}
	if _, err := NewSpace(nil, 0); err == nil {
		t.Fatal("nil mesh was accepted")
	}
}

func TestClockwiseNormal(t *testing.T) {
	// Same two triangles, opposite vertex order. Outward normals must not flip.
	m := &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0, 0, 0},
			{1, 0, 0},
			{0, 1, 0},
			{1, 1, 0},
		},
		ElemGeom:  []mesh.Geom{mesh.Triangle, mesh.Triangle},
		ElemVerts: [][]int{{0, 2, 1}, {1, 2, 3}},
	}
	s, err := NewSpace(m, 0)
	if err != nil {
		t.Fatal(err)
	}
	k, err := AssembleAdvection(s, Velocity{X: 1, Y: 0})
	if err != nil {
		t.Fatal(err)
	}
	if k.At(0, 0) != -1 || k.At(1, 0) != 1 || k.At(1, 1) != -1 || k.At(0, 1) != 0 {
		t.Fatalf("clockwise matrix = [%v %v; %v %v], want [-1 0; 1 -1]",
			k.At(0, 0), k.At(0, 1), k.At(1, 0), k.At(1, 1))
	}
}

// assertRowSums checks the advection residual of the constant state 1.
// Order-1 edge weights are 1/3 and 1/6. Adding those floats leaves a few
// ulps, so a row that is mathematically 0 or -1/2 may miss by about 1e-16.
func assertRowSums(t *testing.T, m *linalg.SparseMatrix, want []float64) {
	t.Helper()
	if m.Height() != len(want) {
		t.Fatalf("height %d, want %d rows", m.Height(), len(want))
	}
	for i, w := range want {
		var sum float64
		for j := 0; j < m.Width(); j++ {
			sum += m.At(i, j)
		}
		if math.Abs(sum-w) > 1e-12 {
			t.Errorf("row %d sum = %v, want %v", i, sum, w)
		}
	}
}

func sameInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func referenceTriangle() *mesh.Mesh {
	return &mesh.Mesh{
		Dim:       2,
		Vertices:  [][3]float64{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
		ElemGeom:  []mesh.Geom{mesh.Triangle},
		ElemVerts: [][]int{{0, 1, 2}},
	}
}

func twoTriangles() *mesh.Mesh {
	return &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0, 0, 0},
			{1, 0, 0},
			{0, 1, 0},
			{1, 1, 0},
		},
		ElemGeom: []mesh.Geom{mesh.Triangle, mesh.Triangle},
		// (0,0)-(1,0)-(0,1) and (1,0)-(1,1)-(0,1).
		ElemVerts: [][]int{{0, 1, 2}, {1, 3, 2}},
	}
}

func TestZeroStepLeavesVector(t *testing.T) {
	m, err := mesh.ReadMeshFile(testdata("center-quad.mesh"))
	if err != nil {
		t.Fatal(err)
	}
	for _, order := range []int{0, 1} {
		s, err := NewSpace(m, order)
		if err != nil {
			t.Fatal(err)
		}
		u := linalg.NewVector(s.TrueVSize())
		for i := 0; i < u.Size(); i++ {
			u.Set(i, 0.5*float64(i+1))
		}
		before := u.Copy()
		if err := ForwardEuler(s, u, Velocity{X: 1, Y: 0}, 0, 0.05); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < u.Size(); i++ {
			if u.At(i) != before.At(i) {
				t.Fatalf("order %d dof %d = %v, want %v", order, i, u.At(i), before.At(i))
			}
		}
	}
}

func TestCenterQuadAdvectionChangesConstant(t *testing.T) {
	m, err := mesh.ReadMeshFile(testdata("center-quad.mesh"))
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewSpace(m, 0)
	if err != nil {
		t.Fatal(err)
	}
	u := linalg.NewVector(s.TrueVSize())
	u.SetAll(1)
	const dt = 0.01
	// A few stable steps. Inflow value 0 must move a constant state.
	if err := ForwardEuler(s, u, Velocity{X: 1, Y: 0}, dt, 3*dt); err != nil {
		t.Fatal(err)
	}
	changed := false
	for i := 0; i < u.Size(); i++ {
		v := u.At(i)
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("dof %d = %v", i, v)
		}
		if v != 1 {
			changed = true
		}
	}
	if !changed {
		t.Fatal("advection left the constant initial state unchanged")
	}
}

func TestCenterQuadOneStep(t *testing.T) {
	m, err := mesh.ReadMeshFile(testdata("center-quad.mesh"))
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewSpace(m, 0)
	if err != nil {
		t.Fatal(err)
	}
	u := linalg.NewVector(s.TrueVSize())
	u.SetAll(1)
	const dt = 0.01
	if err := ForwardEuler(s, u, Velocity{X: 1, Y: 0}, dt, dt); err != nil {
		t.Fatal(err)
	}
	// Each triangle has area 1/4. From a constant state, Ku is the row sum.
	// The inflow row (element 3) sums to -1 and the others sum to 0, so
	// M w = K u gives w = (0, 0, 0, -4) and u <- u + dt w.
	want := []float64{1, 1, 1, 1 - 4*dt}
	for i, w := range want {
		if math.Abs(u.At(i)-w) > 1e-12 {
			t.Fatalf("u[%d] = %v, want %v", i, u.At(i), w)
		}
	}
}

func TestOrderOneAdvectionConverges(t *testing.T) {
	m, err := mesh.ReadMeshFile(testdata("center-quad.mesh"))
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewSpace(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	u := linalg.NewVector(s.TrueVSize())
	u.SetAll(1)
	if err := ForwardEuler(s, u, Velocity{X: 1, Y: 0}, 0.01, 0.03); err != nil {
		t.Fatal(err)
	}
	changed := false
	for i := 0; i < u.Size(); i++ {
		v := u.At(i)
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("dof %d = %v", i, v)
		}
		if v != 1 {
			changed = true
		}
	}
	if !changed {
		t.Fatal("order 1 advection left the constant initial state unchanged")
	}
}

func testdata(name string) string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", name)
}
