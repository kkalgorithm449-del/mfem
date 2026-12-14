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

package linalg_test

import (
	"testing"

	"mfem.org/goport/linalg"
)

func sparseFromRows(rows [][]float64) *linalg.SparseMatrix {
	h := len(rows)
	w := 0
	if h > 0 {
		w = len(rows[0])
	}
	m := linalg.NewSparseMatrix(h, w)
	for i := range rows {
		for j, v := range rows[i] {
			if v != 0 {
				m.Add(i, j, v)
			}
		}
	}
	m.Finalize()
	return m
}

func TestSparseTransposeAndDiag(t *testing.T) {
	// A is 2 x 3, with an empty middle column of A^T.
	// A = [ 0 0 5 ;
	//       7 0 0 ]
	A := sparseFromRows([][]float64{
		{0, 0, 5},
		{7, 0, 0},
	})
	At := A.Transpose()
	if At.Height() != 3 || At.Width() != 2 {
		t.Fatalf("transpose size %d x %d", At.Height(), At.Width())
	}
	near(t, At.At(0, 1), 7, 0)
	near(t, At.At(2, 0), 5, 0)
	near(t, At.At(1, 0), 0, 0)
	near(t, At.At(0, 0), 0, 0)
	near(t, At.At(1, 1), 0, 0)
	near(t, At.At(2, 1), 0, 0)

	// (A^T)^T restores the entries, and A^T x matches the explicit action.
	Att := At.Transpose()
	near(t, Att.At(0, 2), 5, 0)
	near(t, Att.At(1, 0), 7, 0)
	x := linalg.NewVector(2)
	x.Set(0, 3)
	x.Set(1, -2)
	y := linalg.NewVector(3)
	At.Mult(x, y)
	// A^T x = [7*(-2), 0, 5*3]
	near(t, y.At(0), -14, 0)
	near(t, y.At(1), 0, 0)
	near(t, y.At(2), 15, 0)

	// Square matrix with a missing diagonal in row 0.
	S := linalg.NewSparseMatrix(3, 3)
	S.Add(0, 1, 4)
	S.Add(1, 1, -2)
	S.Add(2, 0, 8)
	S.Add(2, 2, 1.5)
	S.Finalize()
	d := S.GetDiag()
	if d.Size() != 3 {
		t.Fatalf("diag size %d", d.Size())
	}
	near(t, d.At(0), 0, 0)
	near(t, d.At(1), -2, 0)
	near(t, d.At(2), 1.5, 0)

	rect := sparseFromRows([][]float64{{1, 2}})
	mustPanic(t, func() { rect.GetDiag() }, "square")
}

func TestSparseMultColumnOrder(t *testing.T) {
	// A row 0 touches B's rows in an order that discovers column 1 before column 0.
	// A = [1 1], B = [0 3; 4 0], AB = [4 3].
	A := sparseFromRows([][]float64{{1, 1}})
	B := sparseFromRows([][]float64{
		{0, 3},
		{4, 0},
	})
	C := linalg.Mult(A, B)
	if C.Height() != 1 || C.Width() != 2 {
		t.Fatalf("product size %d x %d", C.Height(), C.Width())
	}
	near(t, C.At(0, 0), 4, 0)
	near(t, C.At(0, 1), 3, 0)
	if C.J[0] != 0 || C.J[1] != 1 {
		t.Fatalf("product columns not sorted: %v", C.J)
	}

	// [1 2; 0 3] * [4 0; 5 6] = [14 12; 15 18]
	L := sparseFromRows([][]float64{
		{1, 2},
		{0, 3},
	})
	R := sparseFromRows([][]float64{
		{4, 0},
		{5, 6},
	})
	P := linalg.Mult(L, R)
	near(t, P.At(0, 0), 14, 0)
	near(t, P.At(0, 1), 12, 0)
	near(t, P.At(1, 0), 15, 0)
	near(t, P.At(1, 1), 18, 0)
}

func TestRAPProjector(t *testing.T) {
	// 4x4 tridiagonal A and a 4x2 piecewise-constant projector P.
	// A has 2 on the diagonal and 0.5 on the off-diagonals.
	// P groups unknowns (0,1) and (2,3). P^T A P = [5 0.5; 0.5 5].
	A := sparseFromRows([][]float64{
		{2, 0.5, 0, 0},
		{0.5, 2, 0.5, 0},
		{0, 0.5, 2, 0.5},
		{0, 0, 0.5, 2},
	})
	P := sparseFromRows([][]float64{
		{1, 0},
		{1, 0},
		{0, 1},
		{0, 1},
	})
	diag := A.GetDiag()
	for i := 0; i < 4; i++ {
		near(t, diag.At(i), 2, 0)
	}
	R := linalg.RAP(A, P)
	if R.Height() != 2 || R.Width() != 2 {
		t.Fatalf("RAP size %d x %d", R.Height(), R.Width())
	}
	near(t, R.At(0, 0), 5, 1e-15)
	near(t, R.At(0, 1), 0.5, 1e-15)
	near(t, R.At(1, 0), 0.5, 1e-15)
	near(t, R.At(1, 1), 5, 1e-15)

	// Independent triple loop on the original entries: (P^T A P)_ij = sum_{k,l} P_ki A_kl P_lj.
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			sum := 0.0
			for k := 0; k < 4; k++ {
				for l := 0; l < 4; l++ {
					sum += P.At(k, i) * A.At(k, l) * P.At(l, j)
				}
			}
			near(t, R.At(i, j), sum, 1e-15)
		}
	}
}
