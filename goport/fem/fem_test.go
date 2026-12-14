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

package fem

import (
	"math"
	"testing"

	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

func closeTo(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func TestReferenceShapes(t *testing.T) {
	triNodes := [][2]float64{{0, 0}, {1, 0}, {0, 1}}
	for i, p := range triNodes {
		b := referenceBasis(mesh.Triangle, p[0], p[1])
		if b.n != 3 {
			t.Fatalf("triangle dofs = %d", b.n)
		}
		sum := 0.0
		for j := 0; j < 3; j++ {
			want := 0.0
			if i == j {
				want = 1
			}
			if !closeTo(b.phi[j], want, 1e-15) {
				t.Fatalf("phi_%d(%v) = %v, want %v", j, p, b.phi[j], want)
			}
			sum += b.phi[j]
		}
		if !closeTo(sum, 1, 1e-15) {
			t.Fatalf("triangle shape sum at %v = %v", p, sum)
		}
	}

	mid := referenceBasis(mesh.Triangle, 1.0/3.0, 1.0/3.0)
	for j := 0; j < 3; j++ {
		if !closeTo(mid.phi[j], 1.0/3.0, 1e-15) {
			t.Fatalf("centroid phi_%d = %v", j, mid.phi[j])
		}
	}
	wantGrad := [3][2]float64{{-1, -1}, {1, 0}, {0, 1}}
	for j := 0; j < 3; j++ {
		for d := 0; d < 2; d++ {
			if !closeTo(mid.dphi[j][d], wantGrad[j][d], 1e-15) {
				t.Fatalf("tri grad_%d[%d] = %v", j, d, mid.dphi[j][d])
			}
		}
	}

	quadNodes := [][2]float64{{0, 0}, {1, 0}, {1, 1}, {0, 1}}
	for i, p := range quadNodes {
		b := referenceBasis(mesh.Square, p[0], p[1])
		if b.n != 4 {
			t.Fatalf("square dofs = %d", b.n)
		}
		for j := 0; j < 4; j++ {
			want := 0.0
			if i == j {
				want = 1
			}
			if !closeTo(b.phi[j], want, 1e-15) {
				t.Fatalf("square phi_%d(%v) = %v, want %v", j, p, b.phi[j], want)
			}
		}
	}
	center := referenceBasis(mesh.Square, 0.5, 0.5)
	for j := 0; j < 4; j++ {
		if !closeTo(center.phi[j], 0.25, 1e-15) {
			t.Fatalf("square center phi_%d = %v", j, center.phi[j])
		}
	}

	// Gradients from the architecture, evaluated at (0.25, 0.75).
	x, y := 0.25, 0.75
	g := referenceBasis(mesh.Square, x, y)
	want := [4][2]float64{
		{-(1 - y), -(1 - x)},
		{1 - y, -x},
		{y, x},
		{-y, 1 - x},
	}
	var gsum [2]float64
	for j := 0; j < 4; j++ {
		for d := 0; d < 2; d++ {
			if !closeTo(g.dphi[j][d], want[j][d], 1e-15) {
				t.Fatalf("square grad_%d[%d] = %v, want %v", j, d, g.dphi[j][d], want[j][d])
			}
			gsum[d] += g.dphi[j][d]
		}
	}
	if !closeTo(gsum[0], 0, 1e-15) || !closeTo(gsum[1], 0, 1e-15) {
		t.Fatalf("square gradient sum = %v", gsum)
	}
}

func TestReferenceGradientsMatchShapes(t *testing.T) {
	check := func(geom mesh.Geom, x, y float64, n int) {
		t.Helper()
		h := 1e-4
		base := referenceBasis(geom, x, y)
		px := referenceBasis(geom, x+h, y)
		mx := referenceBasis(geom, x-h, y)
		py := referenceBasis(geom, x, y+h)
		my := referenceBasis(geom, x, y-h)
		for i := 0; i < n; i++ {
			dx := (px.phi[i] - mx.phi[i]) / (2 * h)
			dy := (py.phi[i] - my.phi[i]) / (2 * h)
			if !closeTo(dx, base.dphi[i][0], 1e-9) || !closeTo(dy, base.dphi[i][1], 1e-9) {
				t.Fatalf("%v dof %d finite-difference grad (%v,%v), analytic (%v,%v)",
					geom, i, dx, dy, base.dphi[i][0], base.dphi[i][1])
			}
		}
	}
	check(mesh.Triangle, 0.2, 0.3, 3)
	check(mesh.Square, 0.3, 0.7, 4)
}

func TestRightTriangleJacobian(t *testing.T) {
	verts := [][3]float64{{0, 0, 7}, {1, 0, -4}, {0, 1, 2}}
	for _, p := range [][2]float64{{0, 0}, {1.0 / 3.0, 1.0 / 3.0}, {0.2, 0.1}} {
		b := referenceBasis(mesh.Triangle, p[0], p[1])
		J, det := jacobian(verts, 2, b.dphi, b.n)
		if !closeTo(det, 1, 1e-15) {
			t.Fatalf("det(J) at %v = %v, want 1", p, det)
		}
		ident := [2][2]float64{{1, 0}, {0, 1}}
		for i := 0; i < 2; i++ {
			for j := 0; j < 2; j++ {
				if !closeTo(J[i][j], ident[i][j], 1e-15) {
					t.Fatalf("J[%d][%d] at %v = %v", i, j, p, J[i][j])
				}
			}
		}
		for i := 0; i < b.n; i++ {
			g := physicalGrad(J, det, b.dphi[i])
			if !closeTo(g[0], b.dphi[i][0], 1e-15) || !closeTo(g[1], b.dphi[i][1], 1e-15) {
				t.Fatalf("physical grad %d = %v", i, g)
			}
		}
	}

	flipped := [][3]float64{{0, 0, 0}, {0, 1, 0}, {1, 0, 0}}
	b := referenceBasis(mesh.Triangle, 0, 0)
	_, det := jacobian(flipped, 2, b.dphi, b.n)
	if !closeTo(det, -1, 1e-15) {
		t.Fatalf("flipped det = %v, want -1", det)
	}
}

func TestUnitSquareDiffusionAndLoad(t *testing.T) {
	verts := [][3]float64{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}
	b := referenceBasis(mesh.Square, 0.2, 0.4)
	_, det := jacobian(verts, 2, b.dphi, b.n)
	if !closeTo(det, 1, 1e-12) {
		t.Fatalf("unit square det = %v", det)
	}

	// Analytical grad-grad matrix on the unit square.
	want := [4][4]float64{
		{2.0 / 3.0, -1.0 / 6.0, -1.0 / 3.0, -1.0 / 6.0},
		{-1.0 / 6.0, 2.0 / 3.0, -1.0 / 6.0, -1.0 / 3.0},
		{-1.0 / 3.0, -1.0 / 6.0, 2.0 / 3.0, -1.0 / 6.0},
		{-1.0 / 6.0, -1.0 / 3.0, -1.0 / 6.0, 2.0 / 3.0},
	}
	el := elementDiffusion(2, mesh.Square, verts, 1, 0)
	for i := 0; i < 4; i++ {
		sum := 0.0
		for j := 0; j < 4; j++ {
			if !closeTo(el.At(i, j), want[i][j], 1e-12) {
				t.Fatalf("A[%d][%d] = %v, want %v", i, j, el.At(i, j), want[i][j])
			}
			sum += el.At(i, j)
		}
		if !closeTo(sum, 0, 1e-12) {
			t.Fatalf("row %d sum = %v", i, sum)
		}
	}

	load := elementLoad(2, mesh.Square, verts, 1, 0)
	sum := 0.0
	for i, v := range load {
		if !closeTo(v, 0.25, 1e-12) {
			t.Fatalf("load[%d] = %v, want 1/4", i, v)
		}
		sum += v
	}
	if !closeTo(sum, 1, 1e-12) {
		t.Fatalf("load sum = %v, want 1", sum)
	}
}

func TestRectangleArea(t *testing.T) {
	// (0,0), (2,0), (2,1), (0,1) has det(J) = 2 and area 2.
	verts := [][3]float64{{0, 0, 0}, {2, 0, 0}, {2, 1, 0}, {0, 1, 0}}
	b := referenceBasis(mesh.Square, 0.3, 0.8)
	_, det := jacobian(verts, 2, b.dphi, b.n)
	if !closeTo(det, 2, 1e-12) {
		t.Fatalf("det = %v, want 2", det)
	}
	load := elementLoad(2, mesh.Square, verts, 1, 0)
	sum := 0.0
	for _, v := range load {
		sum += v
	}
	if !closeTo(sum, 2, 1e-12) {
		t.Fatalf("area integral = %v, want 2", sum)
	}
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
		ElemAttr: []int{1, 1, 1, 1},
		ElemVerts: [][]int{
			{0, 1, 4},
			{1, 2, 4},
			{2, 3, 4},
			{3, 0, 4},
		},
		BdrGeom: []mesh.Geom{mesh.Segment, mesh.Segment, mesh.Segment, mesh.Segment},
		BdrAttr: []int{1, 1, 1, 1},
		BdrVerts: [][]int{
			{0, 1},
			{1, 2},
			{2, 3},
			{3, 0},
		},
	}
}

func TestCenterElementIntegrals(t *testing.T) {
	m := centerMesh()
	// First triangle (0,0), (1,0), (0.5,0.5). det(J) = 1/2, area = 1/4.
	verts := elementVertices(m, m.ElemVerts[0])
	b := referenceBasis(mesh.Triangle, 1.0/3.0, 1.0/3.0)
	_, det := jacobian(verts, 2, b.dphi, b.n)
	if !closeTo(det, 0.5, 1e-12) {
		t.Fatalf("center triangle det = %v, want 1/2", det)
	}

	el := elementDiffusion(2, mesh.Triangle, verts, 1, 0)
	// |grad phi_center|^2 integrates to 1 on this triangle.
	if !closeTo(el.At(2, 2), 1, 1e-12) {
		t.Fatalf("local center stiffness = %v, want 1", el.At(2, 2))
	}
	load := elementLoad(2, mesh.Triangle, verts, 1, 0)
	for i, v := range load {
		if !closeTo(v, 1.0/12.0, 1e-12) {
			t.Fatalf("local load[%d] = %v, want 1/12", i, v)
		}
	}

	var stiff float64
	var rhs float64
	for e, ids := range m.ElemVerts {
		ev := elementVertices(m, ids)
		ae := elementDiffusion(2, m.ElemGeom[e], ev, 1, e)
		be := elementLoad(2, m.ElemGeom[e], ev, 1, e)
		for a, id := range ids {
			if id == 4 {
				rhs += be[a]
				for c, jd := range ids {
					if jd == 4 {
						stiff += ae.At(a, c)
					}
				}
			}
		}
	}
	if !closeTo(stiff, 4, 1e-12) {
		t.Fatalf("center stiffness = %v, want 4", stiff)
	}
	if !closeTo(rhs, 1.0/3.0, 1e-12) {
		t.Fatalf("center load = %v, want 1/3", rhs)
	}
	if !closeTo(rhs/stiff, 1.0/12.0, 1e-12) {
		t.Fatalf("u = %v, want 1/12", rhs/stiff)
	}
}

func TestCenterLoadVector(t *testing.T) {
	fs, err := NewH1Space(centerMesh(), 1)
	if err != nil {
		t.Fatal(err)
	}
	if fs.TrueVSize() != 5 {
		t.Fatalf("TrueVSize = %d, want 5", fs.TrueVSize())
	}
	lf := NewLinearForm(fs)
	lf.AddDomainLF(1)
	lf.Assemble()
	lf.Assemble() // rebuilds; must not double the load
	got := lf.Vector()
	sum := 0.0
	for i, want := range []float64{1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 3.0} {
		if !closeTo(got.At(i), want, 1e-12) {
			t.Fatalf("b[%d] = %v, want %v", i, got.At(i), want)
		}
		sum += got.At(i)
	}
	if !closeTo(sum, 1, 1e-12) {
		t.Fatalf("load sum = %v, want 1", sum)
	}
}

func TestEssentialTrueDofs(t *testing.T) {
	fs, err := NewH1Space(centerMesh(), 1)
	if err != nil {
		t.Fatal(err)
	}
	got := fs.EssentialTrueDofs([]int{1})
	want := []int{0, 1, 2, 3}
	if len(got) != len(want) {
		t.Fatalf("dofs = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("dofs = %v, want %v", got, want)
		}
	}
	if len(fs.EssentialTrueDofs([]int{0})) != 0 {
		t.Fatalf("marker 0 marked %v", fs.EssentialTrueDofs([]int{0}))
	}
	if len(fs.EssentialTrueDofs(nil)) != 0 {
		t.Fatal("nil marker marked dofs")
	}

	m := centerMesh()
	m.BdrAttr = []int{1, 2, 2, 1}
	fs, err = NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	// Attribute 2 is outside a marker of length 1.
	got = fs.EssentialTrueDofs([]int{1})
	want = []int{0, 1, 3}
	if len(got) != len(want) {
		t.Fatalf("partial dofs = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("partial dofs = %v, want %v", got, want)
		}
	}
	// Attribute 2 is marked, attribute 1 is not.
	got = fs.EssentialTrueDofs([]int{0, 1})
	want = []int{1, 2, 3}
	if len(got) != len(want) {
		t.Fatalf("attr 2 dofs = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("attr 2 dofs = %v, want %v", got, want)
		}
	}
}

func TestNewH1SpaceErrors(t *testing.T) {
	m := centerMesh()
	if _, err := NewH1Space(m, 2); err == nil {
		t.Fatal("order 2 was accepted")
	}
	if _, err := NewH1Space(m, 0); err == nil {
		t.Fatal("order 0 was accepted")
	}
	bad := centerMesh()
	bad.ElemGeom[3] = mesh.Tetrahedron
	if _, err := NewH1Space(bad, 1); err == nil {
		t.Fatal("tetrahedron was accepted")
	}
	flat := centerMesh()
	flat.Dim = 3
	if _, err := NewH1Space(flat, 1); err == nil {
		t.Fatal("dimension 3 was accepted")
	}
	if _, err := NewH1Space(nil, 1); err == nil {
		t.Fatal("nil mesh was accepted")
	}
}

func TestCenterPoisson(t *testing.T) {
	if !linalg.Ready {
		t.Skip("linalg phase has not landed")
	}
	fs, err := NewH1Space(centerMesh(), 1)
	if err != nil {
		t.Fatal(err)
	}
	ess := fs.EssentialTrueDofs([]int{1})

	b := NewLinearForm(fs)
	b.AddDomainLF(1)
	x := NewGridFunction(fs)
	x.SetAll(0)
	a := NewBilinearForm(fs)
	a.AddDiffusion(1)
	// FormLinearSystem assembles. Assemble is not called first.
	A, X, B := a.FormLinearSystem(ess, x, b)
	if A.Height() != 5 {
		t.Fatalf("system height = %d", A.Height())
	}
	prec := linalg.NewGSSmoother(A)
	_, converged := linalg.PCG(A, prec, B, X, 1, 200, 1e-12, 0)
	if !converged {
		t.Fatal("PCG did not converge")
	}
	a.RecoverFEMSolution(X, b, x)
	for _, i := range []int{0, 1, 2, 3} {
		if !closeTo(x.V.At(i), 0, 1e-8) {
			t.Fatalf("corner %d = %v, want 0", i, x.V.At(i))
		}
	}
	if !closeTo(x.V.At(4), 1.0/12.0, 1e-8) {
		t.Fatalf("center = %v, want 1/12", x.V.At(4))
	}
}
