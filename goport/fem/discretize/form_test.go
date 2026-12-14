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

package discretize

import (
	"math"
	"testing"

	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

func meshOf(dim int, geom mesh.Geom, verts [][3]float64, elems [][]int) *mesh.Mesh {
	geoms := make([]mesh.Geom, len(elems))
	for i := range geoms {
		geoms[i] = geom
	}
	return &mesh.Mesh{Dim: dim, Vertices: verts, ElemGeom: geoms, ElemVerts: elems}
}

func refTri() *mesh.Mesh {
	return meshOf(2, mesh.Triangle, [][3]float64{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, [][]int{{0, 1, 2}})
}

func refSquare() *mesh.Mesh {
	return meshOf(2, mesh.Square, [][3]float64{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, [][]int{{0, 1, 2, 3}})
}

func refTet() *mesh.Mesh {
	return meshOf(3, mesh.Tetrahedron,
		[][3]float64{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
		[][]int{{0, 1, 2, 3}})
}

func refCube() *mesh.Mesh {
	return meshOf(3, mesh.Cube, [][3]float64{
		{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
		{0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
	}, [][]int{{0, 1, 2, 3, 4, 5, 6, 7}})
}

func refSeg() *mesh.Mesh {
	return meshOf(1, mesh.Segment, [][3]float64{{0, 0, 0}, {1, 0, 0}}, [][]int{{0, 1}})
}

func centerMesh() *mesh.Mesh {
	return &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0, 0, 0},
			{1, 0, 0},
			{1, 1, 0},
			{0, 1, 0},
			{0.5, 0.5, 0},
		},
		ElemGeom: []mesh.Geom{mesh.Triangle, mesh.Triangle, mesh.Triangle, mesh.Triangle},
		ElemVerts: [][]int{
			{0, 1, 4},
			{1, 2, 4},
			{2, 3, 4},
			{3, 0, 4},
		},
	}
}

func matrixSum(A *linalg.SparseMatrix) (total float64, row []float64) {
	n := A.Height()
	row = make([]float64, n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			v := A.At(i, j)
			row[i] += v
			total += v
		}
	}
	return total, row
}

func assertSymmetric(t *testing.T, A *linalg.SparseMatrix, tol float64) {
	t.Helper()
	n := A.Height()
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if math.Abs(A.At(i, j)-A.At(j, i)) > tol {
				t.Fatalf("A[%d,%d]=%v A[%d,%d]=%v", i, j, A.At(i, j), j, i, A.At(j, i))
			}
		}
	}
}

func TestH1SpaceTriangles(t *testing.T) {
	m := refTri()
	s1, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	if s1.TrueVSize() != 3 {
		t.Fatalf("order 1 size %d", s1.TrueVSize())
	}
	dofs := s1.ElementDofs(0)
	for i, d := range dofs {
		if d != i {
			t.Fatalf("order 1 dofs %v", dofs)
		}
	}
	if s1.Edges() != nil {
		t.Fatalf("order 1 edges %v", s1.Edges())
	}

	s2, err := NewH1Space(m, 2)
	if err != nil {
		t.Fatal(err)
	}
	if s2.TrueVSize() != 6 {
		t.Fatalf("order 2 size %d", s2.TrueVSize())
	}
	dofs = s2.ElementDofs(0)
	if len(dofs) != 6 {
		t.Fatalf("local dofs %v", dofs)
	}
	for i, d := range dofs {
		if d != i {
			t.Fatalf("order 2 dofs %v", dofs)
		}
	}
	edges := s2.Edges()
	wantE := [][2]int{{0, 1}, {1, 2}, {0, 2}}
	if len(edges) != len(wantE) {
		t.Fatalf("edges %v", edges)
	}
	for i := range wantE {
		if edges[i] != wantE[i] {
			t.Fatalf("edges %v want %v", edges, wantE)
		}
	}
}

func TestSharedEdgeDofs(t *testing.T) {
	// Two triangles sharing the edge between vertices 1 and 2.
	m := &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
		},
		ElemGeom:  []mesh.Geom{mesh.Triangle, mesh.Triangle},
		ElemVerts: [][]int{{0, 1, 2}, {1, 3, 2}},
	}
	s, err := NewH1Space(m, 2)
	if err != nil {
		t.Fatal(err)
	}
	// Edges: (0,1), (1,2), (0,2), (1,3), (2,3). Shared (1,2) is edge 1.
	if s.TrueVSize() != 4+5 {
		t.Fatalf("size %d", s.TrueVSize())
	}
	d0 := s.ElementDofs(0)
	d1 := s.ElementDofs(1)
	// Element 0 edge (1,2) is local edge 1, dof slot 4.
	// Element 1 vertices 1,3,2; local edge 2 is (2,1), dof slot 5.
	if d0[4] != d1[5] {
		t.Fatalf("shared dofs %v and %v", d0, d1)
	}
	shared := s.Edges()[d0[4]-m.NV()]
	if shared != [2]int{1, 2} {
		t.Fatalf("shared edge %v", shared)
	}

	s1, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	if s1.TrueVSize() != 4 {
		t.Fatalf("order 1 size %d", s1.TrueVSize())
	}
	if got := s1.ElementDofs(1); len(got) != 3 || got[0] != 1 || got[1] != 3 || got[2] != 2 {
		t.Fatalf("order 1 dofs %v", got)
	}
}

func TestMixedOrder2Layout(t *testing.T) {
	m := &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {2, 0, 0},
		},
		ElemGeom:  []mesh.Geom{mesh.Square, mesh.Triangle},
		ElemVerts: [][]int{{0, 1, 2, 3}, {1, 4, 2}},
	}
	s, err := NewH1Space(m, 2)
	if err != nil {
		t.Fatal(err)
	}
	// 5 vertices, square's 4 edges plus 2 new triangle edges, 1 square bubble.
	if s.TrueVSize() != 5+6+1 {
		t.Fatalf("size %d edges %v", s.TrueVSize(), s.Edges())
	}
	sq := s.ElementDofs(0)
	tri := s.ElementDofs(1)
	if len(sq) != 9 || len(tri) != 6 {
		t.Fatalf("dofs square %v triangle %v", sq, tri)
	}
	// Square local edge 1 is (1,2). Triangle local edge 2 is (2,1).
	if sq[5] != tri[5] {
		t.Fatalf("shared edge dof square %v triangle %v", sq, tri)
	}
	if s.Edges()[sq[5]-5] != [2]int{1, 2} {
		t.Fatalf("edge %v", s.Edges())
	}
}

func TestNewH1SpaceErrors(t *testing.T) {
	if _, err := NewH1Space(nil, 1); err == nil {
		t.Fatal("nil mesh")
	}
	if _, err := NewH1Space(refTri(), 0); err == nil {
		t.Fatal("order 0")
	}
	if _, err := NewH1Space(refTri(), 4); err == nil {
		t.Fatal("order 4")
	}
	if _, err := NewH1Space(refTri(), 3); err != nil {
		t.Fatal("triangle order 3", err)
	}
	if _, err := NewH1Space(refSeg(), 2); err != nil {
		t.Fatal("segment order 2", err)
	}
	if _, err := NewH1Space(refSeg(), 3); err == nil {
		t.Fatal("segment order 3")
	}
	if _, err := NewH1Space(refSquare(), 3); err == nil {
		t.Fatal("square order 3")
	}
	if _, err := NewH1Space(refTet(), 3); err == nil {
		t.Fatal("tet order 3")
	}
	if _, err := NewH1Space(refCube(), 3); err == nil {
		t.Fatal("cube order 3")
	}
	if _, err := NewH1Space(refTet(), 2); err != nil {
		t.Fatal("tet order 2", err)
	}
	if _, err := NewH1Space(refCube(), 2); err != nil {
		t.Fatal("cube order 2", err)
	}
	bad := refTri()
	bad.ElemVerts[0] = []int{0, 1, 9}
	if _, err := NewH1Space(bad, 1); err == nil {
		t.Fatal("bad vertex")
	}
}

func TestReferenceMass(t *testing.T) {
	s, err := NewH1Space(refTri(), 1)
	if err != nil {
		t.Fatal(err)
	}
	bf := NewBilinearForm(s)
	bf.AddMass(ConstantCoefficient{Value: 1})
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	A := bf.Matrix()
	assertSymmetric(t, A, 1e-12)
	// Exact linear mass on the reference triangle: (1+δ_ij)/24.
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			want := 1.0 / 24.0
			if i == j {
				want = 1.0 / 12.0
			}
			near(t, A.At(i, j), want, 1e-12, "mass entry")
		}
	}
	total, rows := matrixSum(A)
	near(t, total, 0.5, 1e-12, "mass sum")
	for _, r := range rows {
		near(t, r, 1.0/6.0, 1e-12, "row sum")
	}

	// Order 2: vertex bases integrate to 0, edge bases to 1/6.
	s2, err := NewH1Space(refTri(), 2)
	if err != nil {
		t.Fatal(err)
	}
	bf = NewBilinearForm(s2)
	bf.AddMass(nil)
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	A = bf.Matrix()
	total, rows = matrixSum(A)
	near(t, total, 0.5, 1e-12, "order 2 mass sum")
	for i, r := range rows {
		want := 1.0 / 6.0
		if i < 3 {
			want = 0
		}
		near(t, r, want, 1e-12, "order 2 row")
	}

	// Scaled triangle, area 3. det = 6. Each order-1 basis integrates to 1.
	scaled := meshOf(2, mesh.Triangle, [][3]float64{{0, 0, 0}, {2, 0, 0}, {0, 3, 0}}, [][]int{{0, 1, 2}})
	ss, err := NewH1Space(scaled, 1)
	if err != nil {
		t.Fatal(err)
	}
	bf = NewBilinearForm(ss)
	bf.AddMass(ConstantCoefficient{Value: 1})
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	total, rows = matrixSum(bf.Matrix())
	near(t, total, 3, 1e-12, "scaled area")
	for _, r := range rows {
		near(t, r, 1, 1e-12, "scaled row")
	}
}

func TestMassVolumes(t *testing.T) {
	cases := []struct {
		name  string
		m     *mesh.Mesh
		order int
		vol   float64
	}{
		{"segment", refSeg(), 1, 1},
		{"segment2", refSeg(), 2, 1},
		{"triangle", refTri(), 1, 0.5},
		{"triangle2", refTri(), 2, 0.5},
		{"square", refSquare(), 1, 1},
		{"square2", refSquare(), 2, 1},
		{"tet", refTet(), 1, 1.0 / 6.0},
		{"tet2", refTet(), 2, 1.0 / 6.0},
		{"cube", refCube(), 1, 1},
		{"cube2", refCube(), 2, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s, err := NewH1Space(tc.m, tc.order)
			if err != nil {
				t.Fatal(err)
			}
			bf := NewBilinearForm(s)
			bf.AddMass(ConstantCoefficient{Value: 1})
			if err := bf.Assemble(); err != nil {
				t.Fatal(err)
			}
			total, _ := matrixSum(bf.Matrix())
			near(t, total, tc.vol, 1e-12, tc.name)
		})
	}
}

func TestSegmentMassMatrix(t *testing.T) {
	s, err := NewH1Space(refSeg(), 1)
	if err != nil {
		t.Fatal(err)
	}
	bf := NewBilinearForm(s)
	bf.AddMass(ConstantCoefficient{Value: 1})
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	A := bf.Matrix()
	near(t, A.At(0, 0), 1.0/3.0, 1e-12, "m00")
	near(t, A.At(1, 1), 1.0/3.0, 1e-12, "m11")
	near(t, A.At(0, 1), 1.0/6.0, 1e-12, "m01")
	near(t, A.At(1, 0), 1.0/6.0, 1e-12, "m10")
}

func TestUnitSquareDiffusion(t *testing.T) {
	s, err := NewH1Space(refSquare(), 1)
	if err != nil {
		t.Fatal(err)
	}
	bf := NewBilinearForm(s)
	bf.AddDiffusion(ConstantCoefficient{Value: 1})
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	want := [4][4]float64{
		{2.0 / 3.0, -1.0 / 6.0, -1.0 / 3.0, -1.0 / 6.0},
		{-1.0 / 6.0, 2.0 / 3.0, -1.0 / 6.0, -1.0 / 3.0},
		{-1.0 / 3.0, -1.0 / 6.0, 2.0 / 3.0, -1.0 / 6.0},
		{-1.0 / 6.0, -1.0 / 3.0, -1.0 / 6.0, 2.0 / 3.0},
	}
	A := bf.Matrix()
	for i := 0; i < 4; i++ {
		sum := 0.0
		for j := 0; j < 4; j++ {
			near(t, A.At(i, j), want[i][j], 1e-12, "diffusion")
			sum += A.At(i, j)
		}
		near(t, sum, 0, 1e-12, "row")
	}
}

func TestDiffusionKernel(t *testing.T) {
	cases := []struct {
		name  string
		m     *mesh.Mesh
		order int
	}{
		{"tri1", refTri(), 1},
		{"tri2", refTri(), 2},
		{"tri3", refTri(), 3},
		{"quad1", refSquare(), 1},
		{"quad2", refSquare(), 2},
		{"tet", refTet(), 1},
		{"tet2", refTet(), 2},
		{"cube", refCube(), 1},
		{"cube2", refCube(), 2},
		{"segment", refSeg(), 1},
		{"segment2", refSeg(), 2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s, err := NewH1Space(tc.m, tc.order)
			if err != nil {
				t.Fatal(err)
			}
			bf := NewBilinearForm(s)
			bf.AddDiffusion(ConstantCoefficient{Value: 1})
			if err := bf.Assemble(); err != nil {
				t.Fatal(err)
			}
			_, rows := matrixSum(bf.Matrix())
			tol := 1e-9
			if (tc.name == "tet" || tc.name == "cube") && tc.order == 1 {
				tol = 1e-10
			}
			for _, r := range rows {
				near(t, r, 0, tol, tc.name)
			}
		})
	}
}

func TestCenterDiffusion(t *testing.T) {
	s, err := NewH1Space(centerMesh(), 1)
	if err != nil {
		t.Fatal(err)
	}
	if s.TrueVSize() != 5 {
		t.Fatalf("size %d", s.TrueVSize())
	}
	in := NewDiffusionIntegrator(ConstantCoefficient{Value: 1})
	for e := 0; e < 4; e++ {
		fe := s.elementFE(e)
		tr, err := s.elementMap(e)
		if err != nil {
			t.Fatal(err)
		}
		el, err := in.AssembleElementMatrix(fe, tr)
		if err != nil {
			t.Fatal(err)
		}
		dofs := s.ElementDofs(e)
		loc := -1
		for i, d := range dofs {
			if d == 4 {
				loc = i
			}
		}
		near(t, el.At(loc, loc), 1, 1e-12, "local center")
	}
	bf := NewBilinearForm(s)
	bf.AddDiffusion(ConstantCoefficient{Value: 1})
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	A := bf.Matrix()
	near(t, A.At(4, 4), 4, 1e-12, "assembled center")
	assertSymmetric(t, A, 1e-12)

	bf2 := NewBilinearForm(s)
	bf2.AddDiffusion(ConstantCoefficient{Value: 2})
	if err := bf2.Assemble(); err != nil {
		t.Fatal(err)
	}
	near(t, bf2.Matrix().At(4, 4), 8, 1e-12, "coef 2")
}

func TestDomainLoad(t *testing.T) {
	s, err := NewH1Space(refTri(), 1)
	if err != nil {
		t.Fatal(err)
	}
	lf := NewLinearForm(s)
	lf.AddDomainIntegrator(NewDomainLFIntegrator(ConstantCoefficient{Value: 1}))
	if err := lf.Assemble(); err != nil {
		t.Fatal(err)
	}
	sum := 0.0
	for i := 0; i < 3; i++ {
		near(t, lf.Vector().At(i), 1.0/6.0, 1e-12, "load")
		sum += lf.Vector().At(i)
	}
	near(t, sum, 0.5, 1e-12, "load sum")

	lf = NewLinearForm(s)
	lf.AddDomainIntegrator(NewDomainLFIntegrator(FunctionCoefficient{F: func(x, y, z float64) float64 {
		return x
	}}))
	if err := lf.Assemble(); err != nil {
		t.Fatal(err)
	}
	// ∫ x φ = (1/24, 1/12, 1/24).
	want := []float64{1.0 / 24.0, 1.0 / 12.0, 1.0 / 24.0}
	sum = 0
	for i, w := range want {
		near(t, lf.Vector().At(i), w, 1e-12, "load x")
		sum += lf.Vector().At(i)
	}
	near(t, sum, 1.0/6.0, 1e-12, "int x")

	// Shifted triangle: physical x = 1+ξ. ∫ x dA = 2/3, not ∫ ξ = 1/6.
	shifted := meshOf(2, mesh.Triangle, [][3]float64{{1, 0, 0}, {2, 0, 0}, {1, 1, 0}}, [][]int{{0, 1, 2}})
	ss, err := NewH1Space(shifted, 1)
	if err != nil {
		t.Fatal(err)
	}
	lf = NewLinearForm(ss)
	lf.AddDomainIntegrator(NewDomainLFIntegrator(FunctionCoefficient{F: func(x, y, z float64) float64 {
		return x
	}}))
	if err := lf.Assemble(); err != nil {
		t.Fatal(err)
	}
	sum = 0
	for i := 0; i < 3; i++ {
		sum += lf.Vector().At(i)
	}
	near(t, sum, 2.0/3.0, 1e-12, "shifted int x")

	if _, err := NewDomainLFIntegrator(nil).AssembleRHSElementVect(s.elementFE(0), mustMap(t, s, 0)); err == nil {
		t.Fatal("nil coefficient accepted")
	}
}

func mustMap(t *testing.T, s *FiniteElementSpace, e int) *IsoparametricTransformation {
	t.Helper()
	tr, err := s.elementMap(e)
	if err != nil {
		t.Fatal(err)
	}
	return tr
}

func TestTetMassRowSums(t *testing.T) {
	s, err := NewH1Space(refTet(), 1)
	if err != nil {
		t.Fatal(err)
	}
	bf := NewBilinearForm(s)
	bf.AddMass(ConstantCoefficient{Value: 1})
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	total, rows := matrixSum(bf.Matrix())
	near(t, total, 1.0/6.0, 1e-12, "tet volume")
	for _, r := range rows {
		near(t, r, 1.0/24.0, 1e-12, "tet basis integral")
	}
}

func TestElasticityRigidMotion(t *testing.T) {
	for _, order := range []int{1, 2} {
		s, err := NewH1Space(refTri(), order)
		if err != nil {
			t.Fatal(err)
		}
		f := NewElasticityForm(s, ConstantCoefficient{Value: 1}, ConstantCoefficient{Value: 1})
		if err := f.Assemble(); err != nil {
			t.Fatal(err)
		}
		nd := s.TrueVSize()
		u := linalg.NewVector(2 * nd)
		for i := 0; i < nd; i++ {
			u.Set(i, 1)
			u.Set(nd+i, -0.5)
		}
		energy, err := f.Energy(u)
		if err != nil {
			t.Fatal(err)
		}
		near(t, energy, 0, 1e-10, "translation")

		// Variable coefficients still give zero energy for a rigid translation.
		f = NewElasticityForm(s,
			FunctionCoefficient{F: func(x, y, z float64) float64 { return 1 + x }},
			FunctionCoefficient{F: func(x, y, z float64) float64 { return 2 + y }},
		)
		if err := f.Assemble(); err != nil {
			t.Fatal(err)
		}
		energy, err = f.Energy(u)
		if err != nil {
			t.Fatal(err)
		}
		near(t, energy, 0, 1e-10, "variable translation")
	}
}

func TestElasticityStretch(t *testing.T) {
	s, err := NewH1Space(refTri(), 1)
	if err != nil {
		t.Fatal(err)
	}
	fe := s.elementFE(0)
	nodes := fe.Nodes()
	nd := s.TrueVSize()
	u := linalg.NewVector(2 * nd)
	dofs := s.ElementDofs(0)
	for i, dof := range dofs {
		u.Set(dof, nodes[i][0])
	}

	cases := []struct {
		lambda, mu, want float64
	}{
		{0, 1, 1},
		{1, 0, 0.5},
		{1, 1, 1.5},
	}
	for _, tc := range cases {
		f := NewElasticityForm(s, ConstantCoefficient{Value: tc.lambda}, ConstantCoefficient{Value: tc.mu})
		if err := f.Assemble(); err != nil {
			t.Fatal(err)
		}
		energy, err := f.Energy(u)
		if err != nil {
			t.Fatal(err)
		}
		near(t, energy, tc.want, 1e-12, "stretch")
		A := f.Matrix()
		n := A.Height()
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				if math.Abs(A.At(i, j)-A.At(j, i)) > 1e-12 {
					t.Fatalf("unsymmetric [%d,%d]", i, j)
				}
			}
		}
	}

	// Order 2 represents the linear field x exactly, so the energy is unchanged.
	s2, err := NewH1Space(refTri(), 2)
	if err != nil {
		t.Fatal(err)
	}
	fe2 := s2.elementFE(0)
	nodes = fe2.Nodes()
	nd = s2.TrueVSize()
	u = linalg.NewVector(2 * nd)
	for i, dof := range s2.ElementDofs(0) {
		u.Set(dof, nodes[i][0])
	}
	f := NewElasticityForm(s2, ConstantCoefficient{Value: 0}, ConstantCoefficient{Value: 1})
	if err := f.Assemble(); err != nil {
		t.Fatal(err)
	}
	energy, err := f.Energy(u)
	if err != nil {
		t.Fatal(err)
	}
	near(t, energy, 1, 1e-12, "order 2 stretch")
}

func TestSquareOrder2Bubble(t *testing.T) {
	s, err := NewH1Space(refSquare(), 2)
	if err != nil {
		t.Fatal(err)
	}
	if s.TrueVSize() != 9 {
		t.Fatalf("size %d", s.TrueVSize())
	}
	if len(s.ElementDofs(0)) != 9 || len(s.Edges()) != 4 {
		t.Fatalf("dofs %v edges %v", s.ElementDofs(0), s.Edges())
	}
}

func TestOrder3TriangleDiffusion(t *testing.T) {
	s, err := NewH1Space(refTri(), 3)
	if err != nil {
		t.Fatal(err)
	}
	if s.TrueVSize() != 10 || len(s.ElementDofs(0)) != 10 {
		t.Fatalf("size %d dofs %v", s.TrueVSize(), s.ElementDofs(0))
	}
	// Edge (2,0) is stored as (0,2), so its two nodes are reversed in basis order.
	want := []int{0, 1, 2, 3, 4, 5, 6, 8, 7, 9}
	got := s.ElementDofs(0)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("dofs %v want %v", got, want)
		}
	}
	fe := s.elementFE(0)
	tr := mustMap(t, s, 0)
	el, err := NewDiffusionIntegrator(ConstantCoefficient{Value: 1}).AssembleElementMatrix(fe, tr)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < fe.NDof(); i++ {
		sum := 0.0
		for j := 0; j < fe.NDof(); j++ {
			sum += el.At(i, j)
		}
		near(t, sum, 0, 1e-8, "order-3 diffusion")
	}
}

func TestOrder3TriangleDomainLoad(t *testing.T) {
	s, err := NewH1Space(refTri(), 3)
	if err != nil {
		t.Fatal(err)
	}
	lf := NewLinearForm(s)
	lf.AddDomainIntegrator(NewDomainLFIntegrator(ConstantCoefficient{Value: 1}))
	if err := lf.Assemble(); err != nil {
		t.Fatal(err)
	}
	sum := 0.0
	for i := 0; i < s.TrueVSize(); i++ {
		sum += lf.Vector().At(i)
	}
	near(t, sum, 0.5, 1e-12, "reference area")
}

func TestOrder2SegmentMass(t *testing.T) {
	s, err := NewH1Space(refSeg(), 2)
	if err != nil {
		t.Fatal(err)
	}
	if s.TrueVSize() != 3 {
		t.Fatalf("size %d", s.TrueVSize())
	}
	if got := s.ElementDofs(0); len(got) != 3 || got[0] != 0 || got[1] != 1 || got[2] != 2 {
		t.Fatalf("dofs %v", s.ElementDofs(0))
	}
	bf := NewBilinearForm(s)
	bf.AddMass(ConstantCoefficient{Value: 1})
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	total, _ := matrixSum(bf.Matrix())
	near(t, total, 1, 1e-12, "segment length")
}

func TestOrder3SharedEdgeNodes(t *testing.T) {
	m := &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
		},
		ElemGeom:  []mesh.Geom{mesh.Triangle, mesh.Triangle},
		ElemVerts: [][]int{{0, 1, 2}, {1, 3, 2}},
	}
	s, err := NewH1Space(m, 3)
	if err != nil {
		t.Fatal(err)
	}
	if s.TrueVSize() != 16 {
		t.Fatalf("size %d", s.TrueVSize())
	}
	d0 := s.ElementDofs(0)
	d1 := s.ElementDofs(1)
	// Shared edge (1,2): element 0 lists it low-to-high, element 1 high-to-low.
	if d0[5] != 6 || d0[6] != 7 || d1[7] != 7 || d1[8] != 6 {
		t.Fatalf("shared dofs %v and %v", d0, d1)
	}
	vals := make([]float64, s.TrueVSize())
	set := make([]bool, s.TrueVSize())
	for e := 0; e < 2; e++ {
		fe := s.elementFE(e)
		tr := mustMap(t, s, e)
		for i, dof := range s.ElementDofs(e) {
			p := tr.Transform(fe.Nodes()[i][0], fe.Nodes()[i][1], fe.Nodes()[i][2])
			if set[dof] && math.Abs(vals[dof]-p[0]) > 1e-12 {
				t.Fatalf("dof %d x %v and %v", dof, vals[dof], p[0])
			}
			vals[dof] = p[0]
			set[dof] = true
		}
	}
}

func TestAssembleIdempotent(t *testing.T) {
	s, err := NewH1Space(refTri(), 1)
	if err != nil {
		t.Fatal(err)
	}
	bf := NewBilinearForm(s)
	bf.AddDiffusion(ConstantCoefficient{Value: 1})
	bf.AddMass(ConstantCoefficient{Value: 1})
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	first := bf.Matrix().At(0, 0)
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	near(t, bf.Matrix().At(0, 0), first, 0, "reassemble")
}
