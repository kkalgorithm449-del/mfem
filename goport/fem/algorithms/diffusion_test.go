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

import "testing"

func TestTriangleDiffusionOnesMatchesRowSums(t *testing.T) {
	verts := [][3]float64{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
	A, err := TriangleDiffusionMatrix(verts, 1)
	if err != nil {
		t.Fatal(err)
	}
	// Reference triangle, centroid rule, coefficient 1.
	want := [][]float64{
		{1, -0.5, -0.5},
		{-0.5, 0.5, 0},
		{-0.5, 0, 0.5},
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			if !closeTo(A.At(i, j), want[i][j], 1e-12) {
				t.Fatalf("A[%d][%d] = %v, want %v", i, j, A.At(i, j), want[i][j])
			}
		}
	}

	ones := []float64{1, 1, 1}
	y, err := ApplyTriangleDiffusion(verts, 1, ones)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		var sum float64
		for j := 0; j < 3; j++ {
			sum += A.At(i, j)
		}
		if !closeTo(y[i], sum, 1e-12) {
			t.Fatalf("A*ones[%d] = %v, row sum %v", i, y[i], sum)
		}
	}

	// A non-constant vector must match the matrix product, not only the kernel.
	x := []float64{1, -2, 0.5}
	y, err = ApplyTriangleDiffusion(verts, 1, x)
	if err != nil {
		t.Fatal(err)
	}
	ax := matvec(A, x)
	for i := 0; i < 3; i++ {
		if !closeTo(y[i], ax[i], 1e-12) {
			t.Fatalf("matvec[%d] = %v, matrix product %v", i, y[i], ax[i])
		}
	}
}

func TestTriangleDiffusionSkewed(t *testing.T) {
	verts := [][3]float64{{0, 0, 0}, {2, 0, 0}, {0.5, 1, 0}}
	const coef = 2.5
	A, err := TriangleDiffusionMatrix(verts, coef)
	if err != nil {
		t.Fatal(err)
	}
	ones := []float64{1, 1, 1}
	y, err := ApplyTriangleDiffusion(verts, coef, ones)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		var sum float64
		for j := 0; j < 3; j++ {
			sum += A.At(i, j)
		}
		if !closeTo(y[i], sum, 1e-12) {
			t.Fatalf("skewed A*ones[%d] = %v, row sum %v", i, y[i], sum)
		}
	}
	x := []float64{0.2, -1, 4}
	y, err = ApplyTriangleDiffusion(verts, coef, x)
	if err != nil {
		t.Fatal(err)
	}
	ax := matvec(A, x)
	for i := 0; i < 3; i++ {
		if !closeTo(y[i], ax[i], 1e-12) {
			t.Fatalf("skewed matvec[%d] = %v, matrix product %v", i, y[i], ax[i])
		}
	}
}

func TestTriangleDiffusionSingular(t *testing.T) {
	verts := [][3]float64{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}}
	if _, err := TriangleDiffusionMatrix(verts, 1); err == nil {
		t.Fatal("singular triangle was assembled")
	}
	if _, err := ApplyTriangleDiffusion(verts, 1, []float64{1, 1, 1}); err == nil {
		t.Fatal("singular triangle matvec was accepted")
	}
}
