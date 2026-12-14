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

func TestUnitSquareDiffusionAndLoad(t *testing.T) {
	m := &mesh.Mesh{
		Dim:       2,
		Vertices:  [][3]float64{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
		ElemGeom:  []mesh.Geom{mesh.Square},
		ElemAttr:  []int{1},
		ElemVerts: [][]int{{0, 1, 2, 3}},
	}
	fs, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	a := NewBilinearForm(fs)
	a.AddDiffusion(1)
	a.Assemble()
	// Analytical grad-grad matrix on the unit square.
	want := [4][4]float64{
		{2.0 / 3.0, -1.0 / 6.0, -1.0 / 3.0, -1.0 / 6.0},
		{-1.0 / 6.0, 2.0 / 3.0, -1.0 / 6.0, -1.0 / 3.0},
		{-1.0 / 3.0, -1.0 / 6.0, 2.0 / 3.0, -1.0 / 6.0},
		{-1.0 / 6.0, -1.0 / 3.0, -1.0 / 6.0, 2.0 / 3.0},
	}
	A := a.Matrix()
	for i := 0; i < 4; i++ {
		sum := 0.0
		for j := 0; j < 4; j++ {
			if !closeTo(A.At(i, j), want[i][j], 1e-12) {
				t.Fatalf("A[%d][%d] = %v, want %v", i, j, A.At(i, j), want[i][j])
			}
			sum += A.At(i, j)
		}
		if !closeTo(sum, 0, 1e-12) {
			t.Fatalf("row %d sum = %v", i, sum)
		}
	}

	lf := NewLinearForm(fs)
	lf.AddDomainLF(1)
	lf.Assemble()
	sum := 0.0
	for i := 0; i < 4; i++ {
		if !closeTo(lf.Vector().At(i), 0.25, 1e-12) {
			t.Fatalf("load[%d] = %v, want 1/4", i, lf.Vector().At(i))
		}
		sum += lf.Vector().At(i)
	}
	if !closeTo(sum, 1, 1e-12) {
		t.Fatalf("load sum = %v, want 1", sum)
	}
}

func TestRectangleArea(t *testing.T) {
	// (0,0), (2,0), (2,1), (0,1) has area 2.
	m := &mesh.Mesh{
		Dim:       2,
		Vertices:  [][3]float64{{0, 0, 0}, {2, 0, 0}, {2, 1, 0}, {0, 1, 0}},
		ElemGeom:  []mesh.Geom{mesh.Square},
		ElemAttr:  []int{1},
		ElemVerts: [][]int{{0, 1, 2, 3}},
	}
	fs, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	lf := NewLinearForm(fs)
	lf.AddDomainLF(1)
	lf.Assemble()
	sum := 0.0
	for i := 0; i < lf.Vector().Size(); i++ {
		sum += lf.Vector().At(i)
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
	fs, err := NewH1Space(centerMesh(), 1)
	if err != nil {
		t.Fatal(err)
	}
	a := NewBilinearForm(fs)
	a.AddDiffusion(1)
	a.Assemble()
	// Four triangles each contribute 1 to the center diagonal, so the
	// assembled stiffness is 4. The center load is 1/3, and u = 1/12.
	if !closeTo(a.Matrix().At(4, 4), 4, 1e-12) {
		t.Fatalf("center stiffness = %v, want 4", a.Matrix().At(4, 4))
	}
	lf := NewLinearForm(fs)
	lf.AddDomainLF(1)
	lf.Assemble()
	if !closeTo(lf.Vector().At(4), 1.0/3.0, 1e-12) {
		t.Fatalf("center load = %v, want 1/3", lf.Vector().At(4))
	}
	if !closeTo(lf.Vector().At(4)/a.Matrix().At(4, 4), 1.0/12.0, 1e-12) {
		t.Fatalf("u = %v, want 1/12", lf.Vector().At(4)/a.Matrix().At(4, 4))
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
