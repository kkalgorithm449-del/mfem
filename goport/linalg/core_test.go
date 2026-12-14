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
	"math"
	"testing"

	"mfem.org/goport/linalg"
)

func denseFromRows(rows [][]float64) *linalg.DenseMatrix {
	h := len(rows)
	w := len(rows[0])
	m := linalg.NewDenseMatrix(h, w)
	for i := range rows {
		for j, v := range rows[i] {
			m.Set(i, j, v)
		}
	}
	return m
}

func vectorFrom(v []float64) *linalg.Vector {
	x := linalg.NewVector(len(v))
	copy(x.Data, v)
	return x
}

func TestDenseSolvePartialPivot(t *testing.T) {
	// First pivot is zero, so elimination has to swap rows.
	// [0 1 1; 1 0 1; 1 1 0] [x] = [1, 2, 3] has solution [2, 1, 0].
	A := denseFromRows([][]float64{
		{0, 1, 1},
		{1, 0, 1},
		{1, 1, 0},
	})
	saved := append([]float64(nil), A.Data...)
	b := vectorFrom([]float64{1, 2, 3})
	x := A.Solve(b)
	near(t, x.At(0), 2, 1e-14)
	near(t, x.At(1), 1, 1e-14)
	near(t, x.At(2), 0, 1e-14)
	if b.At(0) != 1 || b.At(1) != 2 || b.At(2) != 3 {
		t.Fatalf("rhs was modified: %v", b.Data)
	}
	for i := range saved {
		if A.Data[i] != saved[i] {
			t.Fatalf("matrix was modified")
		}
	}

	// A tiny (0,0) entry must not be used as the pivot.
	U := denseFromRows([][]float64{
		{1e-12, 1},
		{1, 1},
	})
	ub := vectorFrom([]float64{1, 2})
	ux := U.Solve(ub)
	// x + y = 2, 1e-12 x + y = 1 => x = 1/(1-1e-12), y = 2-x.
	wantX := 1 / (1 - 1e-12)
	near(t, ux.At(0), wantX, 1e-10)
	near(t, ux.At(1), 2-wantX, 1e-10)

	one := denseFromRows([][]float64{{4}})
	ox := one.Solve(vectorFrom([]float64{2}))
	near(t, ox.At(0), 0.5, 0)

	big := linalg.NewDenseMatrix(9, 9)
	mustPanic(t, func() { big.Solve(linalg.NewVector(9)) }, "<= 8")
	mustPanic(t, func() { A.Solve(linalg.NewVector(2)) }, "rhs")
}

func TestDSmootherPCG(t *testing.T) {
	// Diagonally dominant SPD matrix. One Jacobi sweep from a zero guess
	// is y_i = x_i / A_ii, then PCG uses that as the preconditioner.
	rows := [][]float64{
		{4, 1, 0},
		{1, 4, 1},
		{0, 1, 4},
	}
	A := sparseFromRows(rows)
	rhs := vectorFrom([]float64{1, 2, 3})
	y := linalg.NewVector(3)
	y.SetAll(99)
	jac := linalg.NewDSmoother(A)
	jac.Mult(rhs, y)
	near(t, y.At(0), 1.0/4.0, 0)
	near(t, y.At(1), 2.0/4.0, 0)
	near(t, y.At(2), 3.0/4.0, 0)

	direct := denseFromRows(rows).Solve(rhs)
	x := linalg.NewVector(3)
	x.SetAll(7)
	iters, ok := linalg.PCG(A, jac, rhs, x, 0, 50, 1e-20, 0)
	if !ok {
		t.Fatalf("PCG did not converge in %d iterations, x=%v", iters, x.Data)
	}
	for i := 0; i < 3; i++ {
		near(t, x.At(i), direct.At(i), 1e-8)
	}
	if rhs.At(0) != 1 || rhs.At(2) != 3 {
		t.Fatalf("rhs was modified: %v", rhs.Data)
	}

	missing := linalg.NewSparseMatrix(1, 1)
	missing.Add(0, 0, 0)
	missing.Finalize()
	mustPanic(t, func() {
		linalg.NewDSmoother(missing).Mult(linalg.NewVector(1), linalg.NewVector(1))
	}, "zero diagonal")
}

func TestMINRESIndefinite(t *testing.T) {
	// Symmetric indefinite 4x4, two 2x2 blocks.
	// Top: [1 2; 2 1] [x;y] = [1;0] => x=-1/3, y=2/3.
	// Bottom: [-3 1; 1 -3] [z;w] = [1;0] => z=-3/8, w=-1/8.
	rows := [][]float64{
		{1, 2, 0, 0},
		{2, 1, 0, 0},
		{0, 0, -3, 1},
		{0, 0, 1, -3},
	}
	A := sparseFromRows(rows)
	b := vectorFrom([]float64{1, 0, 1, 0})
	direct := denseFromRows(rows).Solve(b)
	near(t, direct.At(0), -1.0/3.0, 1e-14)
	near(t, direct.At(1), 2.0/3.0, 1e-14)
	near(t, direct.At(2), -3.0/8.0, 1e-14)
	near(t, direct.At(3), -1.0/8.0, 1e-14)

	// MINRES uses ||r||/||b||. CG would square this rtol before comparing energy.
	x := linalg.NewVector(4)
	x.SetAll(5)
	iters, ok := linalg.MINRES(A, b, x, 0, 20, 1e-12, 0)
	if !ok {
		t.Fatalf("MINRES did not converge in %d iterations, x=%v", iters, x.Data)
	}
	for i := 0; i < 4; i++ {
		near(t, x.At(i), direct.At(i), 1e-8)
	}
	if x.At(0) == 5 {
		t.Fatal("MINRES left the initial guess in place")
	}
}

func TestGMRESNonsymmetric(t *testing.T) {
	rows := [][]float64{
		{4, 1, 0, 2},
		{0, 3, 1, 0},
		{1, 0, 5, 1},
		{0, 2, 0, 4},
	}
	A := sparseFromRows(rows)
	b := vectorFrom([]float64{1, 2, 3, 4})
	direct := denseFromRows(rows).Solve(b)

	// Residual of the direct solution should be tiny, which checks the factorization.
	r := linalg.NewVector(4)
	A.Mult(direct, r)
	for i := 0; i < 4; i++ {
		near(t, r.At(i), b.At(i), 1e-12)
	}

	x := linalg.NewVector(4)
	x.SetAll(-3)
	// restart 2 forces a restart on this 4-unknown system.
	iters, ok := linalg.GMRES(A, b, x, 0, 40, 2, 1e-12, 0)
	if !ok {
		t.Fatalf("GMRES did not converge in %d iterations, x=%v", iters, x.Data)
	}
	for i := 0; i < 4; i++ {
		near(t, x.At(i), direct.At(i), 1e-8)
	}
	if b.At(1) != 2 {
		t.Fatalf("rhs was modified: %v", b.Data)
	}
}

func TestBlockVectorAndOperator(t *testing.T) {
	bv := linalg.NewBlockVector([]int{0, 2, 5})
	if bv.NumBlocks() != 2 || len(bv.Data) != 5 {
		t.Fatalf("blocks %d data %d", bv.NumBlocks(), len(bv.Data))
	}
	if bv.BlockSize(0) != 2 || bv.BlockSize(1) != 3 {
		t.Fatalf("sizes %d %d", bv.BlockSize(0), bv.BlockSize(1))
	}
	bv.Block(0).Set(1, 9)
	bv.Block(1).Set(2, 8)
	if bv.Data[1] != 9 || bv.Data[4] != 8 {
		t.Fatalf("segments are not contiguous in Data: %v", bv.Data)
	}
	bv.Data[1] = 4
	if bv.Block(0).At(1) != 4 {
		t.Fatal("block view does not alias Data")
	}
	// A gap between the two views would show up as a shared element.
	if &bv.Block(0).Data[0] != &bv.Data[0] || &bv.Block(1).Data[0] != &bv.Data[2] {
		t.Fatal("block storage is not the parent segment")
	}

	// Diagonal 2-block system: 2x2 then 1x1. Off-diagonal blocks stay unset.
	A0 := sparseFromRows([][]float64{
		{2, 1},
		{0, 3},
	})
	A1 := sparseFromRows([][]float64{{4}})
	op := linalg.NewBlockOperator([]int{0, 2, 3})
	if op.Height() != 3 || op.Width() != 3 || op.NumRowBlocks() != 2 {
		t.Fatalf("operator %d x %d blocks %d", op.Height(), op.Width(), op.NumRowBlocks())
	}
	op.SetDiagonalBlock(0, A0)
	op.SetDiagonalBlock(1, A1)
	x := vectorFrom([]float64{1, 1, 5})
	y := linalg.NewVector(3)
	y.SetAll(9)
	op.Mult(x, y)
	near(t, y.At(0), 3, 0) // 2*1 + 1*1
	near(t, y.At(1), 3, 0) // 3*1
	near(t, y.At(2), 20, 0)
}

func TestComplexMatrix2x2(t *testing.T) {
	A := linalg.NewComplexMatrix(2, 2)
	A.Set(0, 0, 1, 2)
	A.Set(0, 1, 3, 0)
	A.Set(1, 0, 0, 1)
	A.Set(1, 1, 4, -1)
	B := linalg.NewComplexMatrix(2, 2)
	B.Set(0, 0, 2, -1)
	B.Set(0, 1, 0, 1)
	B.Set(1, 0, 1, 1)
	B.Set(1, 1, 2, 0)
	C := linalg.ComplexMult(A, B)
	// Hand product:
	// [7+6i  4+i]
	// [6+5i  7-2i]
	re, im := C.At(0, 0)
	near(t, re, 7, 1e-14)
	near(t, im, 6, 1e-14)
	re, im = C.At(0, 1)
	near(t, re, 4, 1e-14)
	near(t, im, 1, 1e-14)
	re, im = C.At(1, 0)
	near(t, re, 6, 1e-14)
	near(t, im, 5, 1e-14)
	re, im = C.At(1, 1)
	near(t, re, 7, 1e-14)
	near(t, im, -2, 1e-14)

	// i*I times i*I is -I. The imaginary product contributes a minus sign.
	I := linalg.NewComplexMatrix(2, 2)
	I.Set(0, 0, 0, 1)
	I.Set(1, 1, 0, 1)
	P := linalg.ComplexMult(I, I)
	re, im = P.At(0, 0)
	near(t, re, -1, 1e-15)
	near(t, im, 0, 1e-15)
	re, im = P.At(1, 1)
	near(t, re, -1, 1e-15)
	near(t, im, 0, 1e-15)
	re, im = P.At(0, 1)
	near(t, re, 0, 0)
	near(t, im, 0, 0)
}

func TestODEExponential(t *testing.T) {
	// y' = -y, y(0) = 1. At t = 1 the solution is exp(-1).
	decay := func(t float64, y, dydt *linalg.Vector) {
		_ = t
		dydt.Set(0, -y.At(0))
	}
	dt := 0.1
	fe := &linalg.ForwardEuler{F: decay}
	yFE := vectorFrom([]float64{1})
	time := 0.0
	for step := 0; step < 10; step++ {
		time = fe.Step(yFE, time, dt)
	}
	near(t, time, 1, 1e-15)
	near(t, yFE.At(0), math.Pow(0.9, 10), 1e-14)

	rk := &linalg.RK4{F: decay}
	yRK := vectorFrom([]float64{1})
	time = 0
	for step := 0; step < 10; step++ {
		time = rk.Step(yRK, time, dt)
	}
	near(t, time, 1, 1e-15)
	near(t, yRK.At(0), math.Exp(-1), 1e-6)

	// One classical RK4 step of size 1 on y' = -y.
	// k1=-1, k2=-1/2, k3=-3/4, k4=-1/4, y=1-5/8=0.375.
	one := vectorFrom([]float64{1})
	time = rk.Step(one, 0, 1)
	near(t, time, 1, 0)
	near(t, one.At(0), 0.375, 1e-15)

	// y' = t, y(0) = 0 checks that the stage times are the classical ones.
	// RK4 integrates this quadratic exactly: one step of size 1 lands on 1/2.
	clock := func(t float64, y, dydt *linalg.Vector) {
		_ = y
		dydt.Set(0, t)
	}
	rkTime := &linalg.RK4{F: clock}
	yT := vectorFrom([]float64{0})
	if got := rkTime.Step(yT, 0, 1); got != 1 {
		t.Fatalf("clock %g", got)
	}
	near(t, yT.At(0), 0.5, 1e-15)

	feTime := &linalg.ForwardEuler{F: clock}
	yF := vectorFrom([]float64{0})
	tf := 0.0
	// Euler samples f at the left of each step: 0, 0.25, 0.5, 0.75.
	for _, sample := range []float64{0, 0.25, 0.5, 0.75} {
		before := yF.At(0)
		tf = feTime.Step(yF, tf, 0.25)
		near(t, yF.At(0), before+0.25*sample, 1e-15)
	}
	near(t, tf, 1, 0)
	near(t, yF.At(0), 0.375, 1e-15)
}

func TestUnimplementedLibraries(t *testing.T) {
	got := map[string]bool{}
	for _, name := range linalg.Unimplemented {
		got[name] = true
	}
	want := []string{
		"amgxsolver.cpp",
		"amgxsolver.hpp",
		"cpardiso.cpp",
		"cpardiso.hpp",
		"ginkgo.cpp",
		"ginkgo.hpp",
		"hypre.cpp",
		"hypre.hpp",
		"hypre_parcsr.cpp",
		"hypre_parcsr.hpp",
		"mumps.cpp",
		"mumps.hpp",
		"pardiso.cpp",
		"pardiso.hpp",
		"petsc.cpp",
		"petsc.hpp",
		"petscinternals.hpp",
		"slepc.cpp",
		"slepc.hpp",
		"strumpack.cpp",
		"strumpack.hpp",
		"sundials.cpp",
		"sundials.hpp",
		"superlu.cpp",
		"superlu.hpp",
		"solvers.cpp",
		"complex_operator.cpp",
	}
	for _, name := range want {
		if !got[name] {
			t.Fatalf("Unimplemented missing %s", name)
		}
	}
}
