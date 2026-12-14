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

package linalg

import (
	"fmt"
	"math"
)

// CG solves A x = b by the conjugate gradient method, starting from x = 0.
// printIter is ignored.
//
// rtol and atol follow MFEM's free-function convention. The solver stores
// sqrt of each tolerance and stops when the energy (r, r) satisfies
//
//	(r, r) <= max((r0, r0)*rtol, atol)
//
// because it compares energy with nom*relTol*relTol. maxIter is the largest
// iteration index; the loop stops when the next index would exceed it.
// The return values are that iteration index and whether the stop test passed.
func CG(A Operator, b, x *Vector, printIter, maxIter int, rtol, atol float64) (iters int, converged bool) {
	_ = printIter
	return conjugateGradient(A, nil, b, x, maxIter, rtol, atol)
}

// PCG solves A x = b with preconditioner prec, starting from x = 0.
// printIter is ignored. Tolerances match CG, with energy (B r, r).
func PCG(A Operator, prec Solver, b, x *Vector, printIter, maxIter int, rtol, atol float64) (iters int, converged bool) {
	_ = printIter
	return conjugateGradient(A, prec, b, x, maxIter, rtol, atol)
}

func conjugateGradient(A Operator, prec Solver, b, x *Vector, maxIter int, rtol, atol float64) (int, bool) {
	if A.Height() != A.Width() {
		panic("linalg: CG: operator must be square")
	}
	if b.Size() != A.Height() || x.Size() != A.Width() {
		panic("linalg: CG: vector sizes do not match the operator")
	}
	n := x.Size()
	// Copy b before clearing x so a shared buffer still provides the rhs.
	r := b.Copy()
	for i := range x.Data {
		x.Data[i] = 0
	}

	d := NewVector(n)
	var z *Vector
	if prec != nil {
		z = NewVector(n)
		prec.Mult(r, z)
		copy(d.Data, z.Data)
	} else {
		copy(d.Data, r.Data)
	}
	nom := d.Dot(r)
	if !isFinite(nom) {
		panic(fmt.Sprintf("linalg: CG: energy is not finite: %g", nom))
	}
	if nom < 0 {
		return 0, false
	}
	// MFEM sets rel_tol = sqrt(rtol) and abs_tol = sqrt(atol), then
	// stops at nom * rel_tol * rel_tol and abs_tol * abs_tol.
	relTol := math.Sqrt(rtol)
	absTol := math.Sqrt(atol)
	limit := math.Max(nom*relTol*relTol, absTol*absTol)
	if nom <= limit {
		return 0, true
	}

	ad := NewVector(n)
	A.Mult(d, ad)
	den := ad.Dot(d)
	if !isFinite(den) {
		panic(fmt.Sprintf("linalg: CG: (Ad, d) is not finite: %g", den))
	}
	if den == 0 {
		return 0, false
	}

	for iter := 1; ; {
		alpha := nom / den
		for i := 0; i < n; i++ {
			x.Data[i] += alpha * d.Data[i]
			r.Data[i] -= alpha * ad.Data[i]
		}
		var betanom float64
		if prec != nil {
			prec.Mult(r, z)
			betanom = r.Dot(z)
		} else {
			betanom = r.Dot(r)
		}
		if !isFinite(betanom) {
			panic(fmt.Sprintf("linalg: CG: energy is not finite: %g", betanom))
		}
		if betanom < 0 {
			return iter, false
		}
		if betanom <= limit {
			return iter, true
		}
		iter++
		if iter > maxIter {
			return maxIter, false
		}
		beta := betanom / nom
		if prec != nil {
			for i := 0; i < n; i++ {
				d.Data[i] = z.Data[i] + beta*d.Data[i]
			}
		} else {
			for i := 0; i < n; i++ {
				d.Data[i] = r.Data[i] + beta*d.Data[i]
			}
		}
		A.Mult(d, ad)
		den = d.Dot(ad)
		if !isFinite(den) {
			panic(fmt.Sprintf("linalg: CG: (Ad, d) is not finite: %g", den))
		}
		if den == 0 {
			return iter, false
		}
		nom = betanom
	}
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// GSSmoother applies one symmetric Gauss-Seidel sweep from a zero guess.
type GSSmoother struct {
	mat *SparseMatrix
}

func NewGSSmoother(m *SparseMatrix) *GSSmoother {
	return &GSSmoother{mat: m}
}

func (g *GSSmoother) Height() int { return g.mat.Height() }

func (g *GSSmoother) Width() int { return g.mat.Width() }

func (g *GSSmoother) SetOperator(op Operator) {
	m, ok := op.(*SparseMatrix)
	if !ok || m == nil {
		panic("linalg: GSSmoother.SetOperator: operator must be a non-nil *SparseMatrix")
	}
	g.mat = m
}

// Mult zeros y, then applies one forward Gauss-Seidel sweep and one backward sweep.
func (g *GSSmoother) Mult(x, y *Vector) {
	if g.mat == nil {
		panic("linalg: GSSmoother has no matrix")
	}
	y.SetAll(0)
	g.mat.GaussSeidelForward(x, y)
	g.mat.GaussSeidelBackward(x, y)
}

// DSmoother is one Jacobi sweep from a zero guess: y_i = x_i / A_ii.
// The incoming y is overwritten. This is MFEM DSmoother with type Jacobi,
// scale 1, one iteration, and iterative_mode false (DiagScale).
type DSmoother struct {
	mat *SparseMatrix
}

func NewDSmoother(m *SparseMatrix) *DSmoother {
	return &DSmoother{mat: m}
}

func (d *DSmoother) Height() int {
	if d.mat == nil {
		panic("linalg: DSmoother has no matrix")
	}
	return d.mat.Height()
}

func (d *DSmoother) Width() int {
	if d.mat == nil {
		panic("linalg: DSmoother has no matrix")
	}
	return d.mat.Width()
}

func (d *DSmoother) SetOperator(op Operator) {
	m, ok := op.(*SparseMatrix)
	if !ok || m == nil {
		panic("linalg: DSmoother.SetOperator: operator must be a non-nil *SparseMatrix")
	}
	d.mat = m
}

// Mult overwrites y with one diagonal scaling of x.
func (d *DSmoother) Mult(x, y *Vector) {
	if d.mat == nil {
		panic("linalg: DSmoother has no matrix")
	}
	m := d.mat
	m.requireFinalized("DSmoother")
	if m.h != m.w {
		panic("linalg: DSmoother requires a square matrix")
	}
	if x.Size() != m.h || y.Size() != m.h {
		panic("linalg: DSmoother: vector sizes do not match the matrix")
	}
	for i := 0; i < m.h; i++ {
		diag := 0.0
		found := false
		for p := m.I[i]; p < m.I[i+1]; p++ {
			if m.J[p] == i {
				diag = m.Data[p]
				found = true
				break
			}
		}
		if !found {
			panic(fmt.Sprintf("linalg: DSmoother: diagonal not found in row %d", i))
		}
		if diag == 0 {
			panic(fmt.Sprintf("linalg: DSmoother: zero diagonal in row %d", i))
		}
		y.Data[i] = x.Data[i] / diag
	}
}
