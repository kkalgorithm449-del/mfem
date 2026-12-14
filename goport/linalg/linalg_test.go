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
	"fmt"
	"math"
	"strings"
	"testing"

	"mfem.org/goport/linalg"
)

func near(t *testing.T, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Fatalf("got %g, want %g (tol %g)", got, want, tol)
	}
}

func mustPanic(t *testing.T, fn func(), parts ...string) {
	t.Helper()
	defer func() {
		t.Helper()
		rec := recover()
		if rec == nil {
			t.Fatal("expected panic")
		}
		msg := recToString(rec)
		for _, p := range parts {
			if !strings.Contains(msg, p) {
				t.Fatalf("panic %q does not contain %q", msg, p)
			}
		}
	}()
	fn()
}

func recToString(rec any) string { return fmt.Sprint(rec) }

func TestVectorOps(t *testing.T) {
	if !linalg.Ready {
		t.Fatal("Ready is false")
	}
	v := linalg.NewVector(3)
	if v.Size() != 3 || v.At(0) != 0 || v.At(1) != 0 || v.At(2) != 0 {
		t.Fatalf("NewVector = %+v", v.Data)
	}
	v.Set(0, 3)
	v.Set(1, -4)
	v.SetAll(2)
	if v.At(2) != 2 || v.At(0) != 2 {
		t.Fatalf("SetAll = %+v", v.Data)
	}
	v.Set(0, 3)
	v.Set(1, 4)
	v.Set(2, 0)
	v.Scale(0.5)
	near(t, v.At(0), 1.5, 0)
	near(t, v.At(1), 2, 0)
	other := linalg.NewVector(3)
	other.Set(0, 2)
	other.Set(1, -1)
	other.Set(2, 5)
	near(t, v.Dot(other), 1.5*2+2*(-1), 0)
	near(t, v.Norml2(), math.Sqrt(1.5*1.5+4), 1e-15)
	v.Add(2, other)
	near(t, v.At(0), 1.5+4, 0)
	near(t, v.At(1), 2-2, 0)
	near(t, v.At(2), 10, 0)
	cp := v.Copy()
	cp.Set(0, 0)
	if v.At(0) == 0 {
		t.Fatal("Copy shares storage")
	}
}

func TestDenseColumnMajor(t *testing.T) {
	m := linalg.NewDenseMatrix(2, 2)
	m.Set(0, 0, 1)
	m.Set(1, 0, 2)
	m.Set(0, 1, 3)
	m.Set(1, 1, 4)
	m.Add(1, 0, 0.5)
	if m.Height != 2 || m.Width != 2 {
		t.Fatalf("size %d x %d", m.Height, m.Width)
	}
	want := []float64{1, 2.5, 3, 4}
	for i, v := range want {
		if m.Data[i] != v {
			t.Fatalf("Data = %v", m.Data)
		}
	}
	if m.At(1, 0) != 2.5 || m.At(0, 1) != 3 {
		t.Fatalf("At mismatch %+v", m.Data)
	}
}

func TestSparseFinalizeMult(t *testing.T) {
	// Unsorted inserts with a duplicate in column 2 of row 0.
	// A = [ 1.5, 0, -1 ;
	//         0, 4,  0 ;
	//         2, 3,  5 ]
	m := linalg.NewSparseMatrix(3, 3)
	m.Add(0, 2, -0.5)
	m.Add(2, 1, 3)
	m.Add(0, 0, 1.5)
	m.Add(0, 2, -0.5)
	m.Add(1, 1, 4)
	m.Add(2, 0, 2)
	m.Add(2, 2, 5)
	m.Add(2, 2, 0) // summed duplicate stays as an explicit 5
	if len(m.I) != 0 {
		t.Fatal("I is populated before Finalize")
	}
	mustPanic(t, func() { m.At(0, 0) }, "Finalize")
	m.Finalize()
	m.Finalize() // idempotent
	if len(m.I) != 4 {
		t.Fatalf("I = %v", m.I)
	}
	wantI := []int{0, 2, 3, 6}
	wantJ := []int{0, 2, 1, 0, 1, 2}
	wantA := []float64{1.5, -1, 4, 2, 3, 5}
	for i := range wantI {
		if m.I[i] != wantI[i] {
			t.Fatalf("I = %v", m.I)
		}
	}
	for i := range wantJ {
		if m.J[i] != wantJ[i] || m.Data[i] != wantA[i] {
			t.Fatalf("CSR J=%v Data=%v", m.J, m.Data)
		}
	}
	if m.At(0, 1) != 0 || m.At(0, 2) != -1 || m.At(2, 2) != 5 {
		t.Fatalf("At failed, J=%v Data=%v", m.J, m.Data)
	}

	x := linalg.NewVector(3)
	x.Set(0, 1)
	x.Set(1, 2)
	x.Set(2, 3)
	y := linalg.NewVector(3)
	y.SetAll(9)
	m.Mult(x, y)
	near(t, y.At(0), 1.5*1+(-1)*3, 0)
	near(t, y.At(1), 4*2, 0)
	near(t, y.At(2), 2*1+3*2+5*3, 0)
}

func TestAddSubMatrix(t *testing.T) {
	sub := linalg.NewDenseMatrix(2, 2)
	sub.Set(0, 0, 10)
	sub.Set(1, 0, 30)
	sub.Set(0, 1, 20)
	sub.Set(1, 1, 40)
	if sub.Data[0] != 10 || sub.Data[1] != 30 || sub.Data[2] != 20 || sub.Data[3] != 40 {
		t.Fatalf("column-major Data = %v", sub.Data)
	}
	m := linalg.NewSparseMatrix(3, 3)
	// (rows[a], cols[b]) += sub(a, b)
	m.AddSubMatrix([]int{1, 0}, []int{2, 0}, sub)
	m.Finalize()
	near(t, m.At(1, 2), 10, 0)
	near(t, m.At(1, 0), 20, 0)
	near(t, m.At(0, 2), 30, 0)
	near(t, m.At(0, 0), 40, 0)
	near(t, m.At(2, 2), 0, 0)
}

func TestEliminateEssentialBC(t *testing.T) {
	m := linalg.NewSparseMatrix(2, 2)
	m.Add(0, 0, 2)
	m.Add(0, 1, 1)
	m.Add(1, 0, 1)
	m.Add(1, 1, 2)
	x := linalg.NewVector(2)
	x.Set(0, 0.5)
	b := linalg.NewVector(2)
	b.Set(1, 1)
	// Unfinalized on entry: EliminateEssentialBC finalizes first.
	m.EliminateEssentialBC([]int{0}, x, b)
	near(t, m.At(0, 0), 1, 0)
	near(t, m.At(0, 1), 0, 0)
	near(t, m.At(1, 0), 0, 0)
	near(t, m.At(1, 1), 2, 0)
	near(t, b.At(0), 0.5, 0)
	near(t, b.At(1), 0.5, 0) // 1 - A[1,0]*x[0]
}

func TestEliminateEssentialBCSharedColumns(t *testing.T) {
	// Two essential dofs both contribute to the same non-essential row.
	// A third, unsymmetric case checks that the update uses A[j,i], not A[i,j].
	m := linalg.NewSparseMatrix(3, 3)
	vals := []float64{
		2, 0.5, 0.25,
		0.5, 3, 0.5,
		0.25, 0.5, 4,
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			m.Add(i, j, vals[i*3+j])
		}
	}
	x := linalg.NewVector(3)
	x.Set(0, 1)
	x.Set(1, 2)
	x.Set(2, 9)
	b := linalg.NewVector(3)
	b.Set(0, 7)
	b.Set(1, 8)
	b.Set(2, 10)
	m.EliminateEssentialBC([]int{0, 1, 0}, x, b)
	near(t, b.At(2), 8.75, 0) // 10 - 0.25*1 - 0.5*2
	near(t, b.At(0), 1, 0)
	near(t, b.At(1), 2, 0)
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			want := 0.0
			if i == j && i < 2 {
				want = 1
			}
			if i == 2 && j == 2 {
				want = 4
			}
			near(t, m.At(i, j), want, 0)
		}
	}

	u := linalg.NewSparseMatrix(2, 2)
	u.Add(0, 0, 5)
	u.Add(0, 1, 9)
	u.Add(1, 0, 7)
	u.Add(1, 1, 6)
	ux := linalg.NewVector(2)
	ux.Set(0, 2)
	ub := linalg.NewVector(2)
	ub.Set(0, 1)
	ub.Set(1, 4)
	u.EliminateEssentialBC([]int{0}, ux, ub)
	near(t, ub.At(1), 4-14, 0) // uses A[1,0] == 7, not A[0,1] == 9
	near(t, ub.At(0), 2, 0)
	near(t, u.At(0, 0), 1, 0)
	near(t, u.At(0, 1), 0, 0)
	near(t, u.At(1, 0), 0, 0)
	near(t, u.At(1, 1), 6, 0)
}

func TestEliminateInsertsMissingDiagonal(t *testing.T) {
	m := linalg.NewSparseMatrix(2, 2)
	m.Add(0, 1, 1)
	m.Add(1, 0, 1)
	m.Add(1, 1, 2)
	x := linalg.NewVector(2)
	x.Set(0, 4)
	b := linalg.NewVector(2)
	b.Set(1, 3)
	m.EliminateEssentialBC([]int{0}, x, b)
	near(t, m.At(0, 0), 1, 0)
	near(t, m.At(0, 1), 0, 0)
	near(t, m.At(1, 0), 0, 0)
	near(t, m.At(1, 1), 2, 0)
	near(t, b.At(0), 4, 0)
	near(t, b.At(1), -1, 0)
	// Inserted diagonal keeps the row sorted.
	if m.J[m.I[0]] != 0 {
		t.Fatalf("row 0 columns = %v", m.J[m.I[0]:m.I[1]])
	}
}

func TestGaussSeidel(t *testing.T) {
	m := linalg.NewSparseMatrix(2, 2)
	m.Add(0, 0, 2)
	m.Add(1, 0, 1)
	m.Add(1, 1, 4)
	m.Finalize()
	x := linalg.NewVector(2)
	x.Set(0, 2)
	x.Set(1, 6)

	y := linalg.NewVector(2)
	y.SetAll(8)
	m.GaussSeidelForward(x, y)
	near(t, y.At(0), 1, 0)
	near(t, y.At(1), 1.25, 0)

	y.SetAll(0)
	m.GaussSeidelBackward(x, y)
	near(t, y.At(1), 1.5, 0)
	near(t, y.At(0), 1, 0)

	// Consistent zero diagonal keeps the rhs value. Inconsistent panics.
	z := linalg.NewSparseMatrix(2, 2)
	z.Add(0, 0, 0)
	z.Add(0, 1, 2)
	z.Add(1, 0, 4)
	z.Add(1, 1, 5)
	z.Finalize()
	rhs := linalg.NewVector(2)
	rhs.Set(0, 6)
	rhs.Set(1, 10)
	sol := linalg.NewVector(2)
	sol.Set(0, 9)
	sol.Set(1, 3)
	z.GaussSeidelForward(rhs, sol)
	near(t, sol.At(0), 6, 0)
	near(t, sol.At(1), (10-4.0*6)/5, 0)

	badRHS := linalg.NewVector(2)
	badRHS.Set(0, 6.5)
	badRHS.Set(1, 10)
	bad := linalg.NewVector(2)
	bad.Set(0, 9)
	bad.Set(1, 3) // off-diagonal sum is 2*3 = 6, which is not 6.5
	mustPanic(t, func() { z.GaussSeidelForward(badRHS, bad) }, "zero diagonal", "inconsistent", "row 0")
}

func TestGSSmootherAndPCG(t *testing.T) {
	// A = [4 1; 1 3], b = [1, 2], solution [1/11, 7/11].
	A := linalg.NewSparseMatrix(2, 2)
	A.Add(0, 0, 4)
	A.Add(1, 0, 1)
	A.Add(0, 1, 1)
	A.Add(1, 1, 3)
	A.Finalize()

	rhs := linalg.NewVector(2)
	rhs.Set(0, 1)
	rhs.Set(1, 2)
	y := linalg.NewVector(2)
	y.SetAll(100)
	sm := linalg.NewGSSmoother(A)
	if sm.Height() != 2 || sm.Width() != 2 {
		t.Fatalf("smoother size %d x %d", sm.Height(), sm.Width())
	}
	sm.Mult(rhs, y)
	// Forward from 0, then backward.
	y1 := (2 - 0.25) / 3
	y0 := (1 - y1) / 4
	near(t, y.At(0), y0, 1e-15)
	near(t, y.At(1), y1, 1e-15)

	other := linalg.NewSparseMatrix(1, 1)
	other.Add(0, 0, 1)
	other.Finalize()
	sm.SetOperator(other)
	if sm.Height() != 1 || sm.Width() != 1 {
		t.Fatalf("SetOperator size %d x %d", sm.Height(), sm.Width())
	}
	sm.SetOperator(A)

	mustPanic(t, func() { sm.SetOperator(badOp{}) }, "SparseMatrix")

	b := rhs.Copy()
	x := linalg.NewVector(2)
	x.SetAll(99)
	iters, ok := linalg.PCG(A, sm, b, x, 1, 50, 1e-24, 0)
	if !ok {
		t.Fatalf("PCG did not converge in %d iterations, x=%v", iters, x.Data)
	}
	if iters < 1 {
		t.Fatalf("iters = %d", iters)
	}
	near(t, x.At(0), 1.0/11.0, 1e-8)
	near(t, x.At(1), 7.0/11.0, 1e-8)
	if b.At(0) != 1 || b.At(1) != 2 {
		t.Fatalf("b was modified: %v", b.Data)
	}
	t.Logf("PCG iterations %d, x=%v", iters, x.Data)
}

func TestCGDiagonal(t *testing.T) {
	A := linalg.NewSparseMatrix(2, 2)
	A.Add(0, 0, 2)
	A.Add(1, 1, 5)
	A.Finalize()
	b := linalg.NewVector(2)
	b.Set(0, 4)
	b.Set(1, 15)
	x := linalg.NewVector(2)
	x.SetAll(7) // ignored: CG starts at 0
	iters, ok := linalg.CG(A, b, x, 0, 10, 1e-24, 0)
	if !ok {
		t.Fatalf("CG did not converge, iters=%d x=%v", iters, x.Data)
	}
	near(t, x.At(0), 2, 1e-12)
	near(t, x.At(1), 3, 1e-12)
	if iters != 2 {
		t.Fatalf("iters = %d, x=%v", iters, x.Data)
	}

	// One CG step on a diagonal with two distinct entries, then the MFEM
	// energy test (not a plain relative residual) stops the second step.
	// b is 0.1*[2, 8], A = diag(2, 8). After one iteration the energy is
	// 0.01 * 9792/4225 ≈ 0.02318.
	D := linalg.NewSparseMatrix(2, 2)
	D.Add(0, 0, 2)
	D.Add(1, 1, 8)
	D.Finalize()
	rb := linalg.NewVector(2)
	rb.Set(0, 0.2)
	rb.Set(1, 0.8)
	rx := linalg.NewVector(2)
	iters, ok = linalg.CG(D, rb, rx, 0, 5, 0.1, 0)
	if !ok || iters != 1 {
		t.Fatalf("rtol stop: iters=%d converged=%v x=%v", iters, ok, rx.Data)
	}
	near(t, rx.At(0), 0.1*17.0/65.0, 1e-12)
	near(t, rx.At(1), 0.1*68.0/65.0, 1e-12)

	ax := linalg.NewVector(2)
	iters, ok = linalg.CG(D, rb, ax, 0, 5, 0, 0.05)
	if !ok || iters != 1 {
		t.Fatalf("atol stop: iters=%d converged=%v x=%v", iters, ok, ax.Data)
	}
	near(t, ax.At(0), rx.At(0), 0)
	near(t, ax.At(1), rx.At(1), 0)

	// maxIter is the highest index that is allowed to run.
	lx := linalg.NewVector(2)
	iters, ok = linalg.CG(D, rb, lx, 0, 1, 1e-30, 0)
	if ok || iters != 1 {
		t.Fatalf("maxIter stop: iters=%d converged=%v", iters, ok)
	}
	near(t, lx.At(0), rx.At(0), 1e-12)
}

type badOp struct{}

func (badOp) Height() int { return 1 }
func (badOp) Width() int  { return 1 }
func (badOp) Mult(x, y *linalg.Vector) {
	y.SetAll(0)
}
