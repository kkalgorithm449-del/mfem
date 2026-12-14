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

package algorithms

import (
	"math"
	"testing"

	"mfem.org/goport/linalg"
)

func closeTo(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func denseFrom(rows ...[]float64) *linalg.DenseMatrix {
	h := len(rows)
	w := len(rows[0])
	m := linalg.NewDenseMatrix(h, w)
	for i := 0; i < h; i++ {
		for j := 0; j < w; j++ {
			m.Set(i, j, rows[i][j])
		}
	}
	return m
}

func matvec(A *linalg.DenseMatrix, x []float64) []float64 {
	y := make([]float64, A.Height)
	for i := 0; i < A.Height; i++ {
		for j := 0; j < A.Width; j++ {
			y[i] += A.At(i, j) * x[j]
		}
	}
	return y
}

// cramer3 solves a 3x3 system by Cramer's rule. It is independent of the
// package LU used inside static condensation.
func cramer3(A *linalg.DenseMatrix, b []float64) []float64 {
	m := [3][3]float64{}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			m[i][j] = A.At(i, j)
		}
	}
	det := func(a [3][3]float64) float64 {
		return a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1]) -
			a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0]) +
			a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0])
	}
	d := det(m)
	x := make([]float64, 3)
	for col := 0; col < 3; col++ {
		mc := m
		for row := 0; row < 3; row++ {
			mc[row][col] = b[row]
		}
		x[col] = det(mc) / d
	}
	return x
}

func TestTriangleInteriorDofsOrder1(t *testing.T) {
	if TriangleInteriorDofs(1) != 0 {
		t.Fatalf("order-1 triangle interior dofs = %d, want 0", TriangleInteriorDofs(1))
	}
}

func TestStaticCondenseAnalytic(t *testing.T) {
	// One interior unknown (index 2) and two boundary unknowns.
	A := denseFrom(
		[]float64{4, 1, 1},
		[]float64{1, 4, 1},
		[]float64{1, 1, 4},
	)
	b := []float64{1, 2, 3}
	want := []float64{0, 1.0 / 3.0, 2.0 / 3.0}

	direct := cramer3(A, b)
	for i := range want {
		if !closeTo(direct[i], want[i], 1e-12) {
			t.Fatalf("direct[%d] = %v, want %v", i, direct[i], want[i])
		}
	}

	s, err := Condense(A, b, []int{2})
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Boundary) != 2 || s.Boundary[0] != 0 || s.Boundary[1] != 1 {
		t.Fatalf("boundary = %v", s.Boundary)
	}
	if len(s.Interior) != 1 || s.Interior[0] != 2 {
		t.Fatalf("interior = %v", s.Interior)
	}
	if s.S.Height != 2 || s.S.Width != 2 {
		t.Fatalf("Schur size = %d x %d", s.S.Height, s.S.Width)
	}
	// S = [[15/4, 3/4], [3/4, 15/4]], sb = [1/4, 5/4].
	wantS := [][]float64{{3.75, 0.75}, {0.75, 3.75}}
	wantSB := []float64{0.25, 1.25}
	for i := 0; i < 2; i++ {
		if !closeTo(s.SB[i], wantSB[i], 1e-12) {
			t.Fatalf("sb[%d] = %v, want %v", i, s.SB[i], wantSB[i])
		}
		for j := 0; j < 2; j++ {
			if !closeTo(s.S.At(i, j), wantS[i][j], 1e-12) {
				t.Fatalf("S[%d][%d] = %v, want %v", i, j, s.S.At(i, j), wantS[i][j])
			}
		}
	}

	got, err := s.Solve()
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if !closeTo(got[i], direct[i], 1e-10) || !closeTo(got[i], want[i], 1e-10) {
			t.Fatalf("x[%d] = %v, direct %v, analytic %v", i, got[i], direct[i], want[i])
		}
	}
	// The original matrix is unchanged.
	if !closeTo(A.At(0, 0), 4, 0) {
		t.Fatal("Condense modified A")
	}
}

func TestStaticCondenseManufactured(t *testing.T) {
	// Interior dof is not the last index. The oracle is A*(known x).
	A := denseFrom(
		[]float64{5, 1, 0.25},
		[]float64{1, 4, -0.5},
		[]float64{0.25, -0.5, 6},
	)
	want := []float64{0.3, -0.7, 1.1}
	b := matvec(A, want)
	s, err := Condense(A, b, []int{1})
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Solve()
	if err != nil {
		t.Fatal(err)
	}
	direct := cramer3(A, b)
	for i := range want {
		if !closeTo(got[i], want[i], 1e-10) || !closeTo(got[i], direct[i], 1e-10) {
			t.Fatalf("x[%d] = %v, want %v, direct %v", i, got[i], want[i], direct[i])
		}
	}

	// Two interior unknowns in a 4x4 SPD matrix.
	A4 := denseFrom(
		[]float64{5, 1, 1, 1},
		[]float64{1, 5, 1, 1},
		[]float64{1, 1, 5, 1},
		[]float64{1, 1, 1, 5},
	)
	want4 := []float64{1, -2, 3, 0.5}
	b4 := matvec(A4, want4)
	s4, err := Condense(A4, b4, []int{1, 3})
	if err != nil {
		t.Fatal(err)
	}
	if s4.S.Height != 2 {
		t.Fatalf("reduced size = %d", s4.S.Height)
	}
	got4, err := s4.Solve()
	if err != nil {
		t.Fatal(err)
	}
	for i := range want4 {
		if !closeTo(got4[i], want4[i], 1e-10) {
			t.Fatalf("x4[%d] = %v, want %v", i, got4[i], want4[i])
		}
	}
}

func TestStaticCondenseNoInterior(t *testing.T) {
	// Order-1 triangle: the element matrix has no bubble to eliminate.
	if TriangleInteriorDofs(1) != 0 {
		t.Fatal("order-1 triangle reported an interior dof")
	}
	A := denseFrom(
		[]float64{2, 0.5, 0},
		[]float64{0.5, 3, 0.25},
		[]float64{0, 0.25, 4},
	)
	want := []float64{1, -1, 0.5}
	b := matvec(A, want)
	s, err := Condense(A, b, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Interior) != 0 || s.S.Height != 3 {
		t.Fatalf("empty interior produced interior %v and size %d", s.Interior, s.S.Height)
	}
	got, err := s.Solve()
	if err != nil {
		t.Fatal(err)
	}
	direct := cramer3(A, b)
	for i := range want {
		if !closeTo(got[i], want[i], 1e-10) || !closeTo(got[i], direct[i], 1e-10) {
			t.Fatalf("x[%d] = %v, want %v, direct %v", i, got[i], want[i], direct[i])
		}
	}
}

func TestStaticCondenseNonsymmetric(t *testing.T) {
	A := denseFrom(
		[]float64{2, 1, 0},
		[]float64{0, 3, 1},
		[]float64{1, 0, 4},
	)
	want := []float64{1, 2, 3}
	b := matvec(A, want)
	got, err := mustCondense(A, b, []int{1})
	if err != nil {
		t.Fatal(err)
	}
	direct := cramer3(A, b)
	for i := range want {
		if !closeTo(got[i], want[i], 1e-10) || !closeTo(got[i], direct[i], 1e-10) {
			t.Fatalf("x[%d] = %v, want %v, direct %v", i, got[i], want[i], direct[i])
		}
	}
}

func TestStaticCondenseRejects(t *testing.T) {
	A := denseFrom([]float64{1, 0}, []float64{0, 1})
	if _, err := Condense(A, []float64{1}, []int{0}); err == nil {
		t.Fatal("short right-hand side was accepted")
	}
	if _, err := Condense(A, []float64{1, 2}, []int{0, 0}); err == nil {
		t.Fatal("duplicate interior dof was accepted")
	}
	if _, err := Condense(A, []float64{1, 2}, []int{2}); err == nil {
		t.Fatal("out-of-range interior dof was accepted")
	}
	singular := denseFrom([]float64{0, 0}, []float64{0, 0})
	if _, err := Condense(singular, []float64{1, 1}, []int{0}); err == nil {
		t.Fatal("singular interior block was accepted")
	}
	if _, err := Condense(nil, nil, nil); err == nil {
		t.Fatal("nil matrix was accepted")
	}
}

func mustCondense(A *linalg.DenseMatrix, b []float64, interior []int) ([]float64, error) {
	s, err := Condense(A, b, interior)
	if err != nil {
		return nil, err
	}
	return s.Solve()
}
