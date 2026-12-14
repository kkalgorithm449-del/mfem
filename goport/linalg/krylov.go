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

// MINRES solves A x = b from x = 0 by the unpreconditioned MINRES recurrence
// in MINRESSolver::Mult (van der Vorst, Fig. 6.9). A should be symmetric;
// it may be indefinite. printIter is ignored.
//
// rtol and atol are tolerances on the Euclidean residual, not CG's squared
// energy. The iteration stops when
//
//	||r|| <= max(rtol*||b||, atol)
//
// which is the relative residual ||r||/||b|| when atol is 0 and b is not 0.
// CG and PCG still use MFEM's squared energy convention and are unchanged.
// The norm above is MINRES's recurrence estimate of ||r||. With no
// preconditioner that estimate is ||r||_2.
func MINRES(A Operator, b, x *Vector, printIter, maxIter int, rtol, atol float64) (iters int, converged bool) {
	_ = printIter
	n, rhs := prepareKrylov(A, b, x, "MINRES")
	beta := rhs.Norml2()
	if !isFinite(beta) {
		panic(fmt.Sprintf("linalg: MINRES: residual is not finite: %g", beta))
	}
	limit := residualLimit(beta, rtol, atol)
	if beta <= limit {
		return 0, true
	}
	if maxIter < 1 {
		return 0, false
	}

	v1 := rhs.Copy()
	v0 := NewVector(n)
	w0 := NewVector(n)
	w1 := NewVector(n)
	q := NewVector(n)
	eta := beta
	gamma0, gamma1 := 1.0, 1.0
	sigma0, sigma1 := 0.0, 0.0

	for it := 1; it <= maxIter; it++ {
		if beta == 0 || !isFinite(beta) {
			panic(fmt.Sprintf("linalg: MINRES: beta is not usable: %g", beta))
		}
		v1.Scale(1 / beta)
		A.Mult(v1, q)
		alpha := v1.Dot(q)
		if !isFinite(alpha) {
			panic(fmt.Sprintf("linalg: MINRES: alpha is not finite: %g", alpha))
		}
		if it > 1 {
			q.Add(-beta, v0)
		}
		for i := 0; i < n; i++ {
			v0.Data[i] = q.Data[i] - alpha*v1.Data[i]
		}

		// delta, rho2, and rho3 use the beta from the previous Lanczos vector.
		// The new beta is ||v0|| and enters only rho1, matching solvers.cpp.
		delta := gamma1*alpha - gamma0*sigma1*beta
		rho3 := sigma0 * beta
		rho2 := sigma1*alpha + gamma0*gamma1*beta
		beta = v0.Norml2()
		if !isFinite(beta) {
			panic(fmt.Sprintf("linalg: MINRES: beta is not finite: %g", beta))
		}
		rho1 := math.Hypot(delta, beta)
		if rho1 == 0 || !isFinite(rho1) {
			return it, false
		}

		switch {
		case it == 1:
			inv := 1 / rho1
			for i := 0; i < n; i++ {
				w0.Data[i] = inv * v1.Data[i]
			}
		case it == 2:
			c0 := 1 / rho1
			c1 := -rho2 / rho1
			for i := 0; i < n; i++ {
				w0.Data[i] = c0*v1.Data[i] + c1*w1.Data[i]
			}
		default:
			c0 := -rho3 / rho1
			c1 := -rho2 / rho1
			c2 := 1 / rho1
			for i := 0; i < n; i++ {
				w0.Data[i] = c0*w0.Data[i] + c1*w1.Data[i] + c2*v1.Data[i]
			}
		}

		gamma0 = gamma1
		gamma1 = delta / rho1
		x.Add(gamma1*eta, w0)
		sigma0 = sigma1
		sigma1 = beta / rho1
		eta = -sigma1 * eta
		if !isFinite(eta) {
			panic(fmt.Sprintf("linalg: MINRES: eta is not finite: %g", eta))
		}
		if math.Abs(eta) <= limit {
			return it, true
		}
		v0, v1 = v1, v0
		w0, w1 = w1, w0
	}
	return maxIter, false
}

// GMRES solves A x = b from x = 0 by restarted GMRES, following
// GMRESSolver::Mult and the plane rotations in solvers.cpp.
// restart is the Krylov dimension between restarts. A value below 1 selects
// 50, MFEM's default. printIter is ignored. A may be nonsymmetric.
//
// rtol and atol are tolerances on the Euclidean residual, not CG's squared
// energy. The iteration stops when
//
//	||r|| <= max(rtol*||b||, atol)
//
// which is the relative residual ||r||/||b|| when atol is 0 and b is not 0.
// Inside a cycle, ||r|| is the Givens estimate |s_{i+1}|. After a restart it
// is the true ||b - A x||. CG and PCG still use MFEM's squared energy
// convention and are unchanged.
func GMRES(A Operator, b, x *Vector, printIter, maxIter, restart int, rtol, atol float64) (iters int, converged bool) {
	_ = printIter
	n, rhs := prepareKrylov(A, b, x, "GMRES")
	if restart < 1 {
		restart = 50
	}
	beta := rhs.Norml2()
	if !isFinite(beta) {
		panic(fmt.Sprintf("linalg: GMRES: residual is not finite: %g", beta))
	}
	limit := residualLimit(beta, rtol, atol)
	if beta <= limit {
		return 0, true
	}
	if maxIter < 1 {
		return 0, false
	}

	H := NewDenseMatrix(restart+1, restart)
	s := NewVector(restart + 1)
	cs := make([]float64, restart)
	sn := make([]float64, restart)
	w := NewVector(n)
	r := rhs.Copy()
	v := make([]*Vector, restart+1)

	steps := 0
	for steps < maxIter {
		scaleInto(v, 0, n, r, 1/beta)
		for i := range s.Data {
			s.Data[i] = 0
		}
		s.Data[0] = beta

		i := 0
		for i < restart && steps < maxIter {
			A.Mult(v[i], w)
			for k := 0; k <= i; k++ {
				hik := w.Dot(v[k])
				H.Set(k, i, hik)
				w.Add(-hik, v[k])
			}
			hnext := w.Norml2()
			if !isFinite(hnext) {
				panic(fmt.Sprintf("linalg: GMRES: ||w|| is not finite: %g", hnext))
			}
			H.Set(i+1, i, hnext)
			if hnext == 0 {
				scaleInto(v, i+1, n, w, 0)
			} else {
				scaleInto(v, i+1, n, w, 1/hnext)
			}
			for k := 0; k < i; k++ {
				dx, dy := applyPlaneRotation(H.At(k, i), H.At(k+1, i), cs[k], sn[k])
				H.Set(k, i, dx)
				H.Set(k+1, i, dy)
			}
			cs[i], sn[i] = generatePlaneRotation(H.At(i, i), H.At(i+1, i))
			dx, dy := applyPlaneRotation(H.At(i, i), H.At(i+1, i), cs[i], sn[i])
			H.Set(i, i, dx)
			H.Set(i+1, i, dy)
			s.Data[i], s.Data[i+1] = applyPlaneRotation(s.Data[i], s.Data[i+1], cs[i], sn[i])

			steps++
			resid := math.Abs(s.Data[i+1])
			if !isFinite(resid) {
				panic(fmt.Sprintf("linalg: GMRES: residual is not finite: %g", resid))
			}
			if resid <= limit {
				gmresUpdate(x, i, H, s, v)
				return steps, true
			}
			i++
		}
		if i == 0 {
			break
		}
		gmresUpdate(x, i-1, H, s, v)
		A.Mult(x, r)
		for t := 0; t < n; t++ {
			r.Data[t] = rhs.Data[t] - r.Data[t]
		}
		beta = r.Norml2()
		if !isFinite(beta) {
			panic(fmt.Sprintf("linalg: GMRES: residual is not finite: %g", beta))
		}
		if beta <= limit {
			return steps, true
		}
	}
	return steps, false
}

func prepareKrylov(A Operator, b, x *Vector, name string) (int, *Vector) {
	if A.Height() != A.Width() {
		panic("linalg: " + name + ": operator must be square")
	}
	if b.Size() != A.Height() || x.Size() != A.Width() {
		panic("linalg: " + name + ": vector sizes do not match the operator")
	}
	rhs := b.Copy()
	for i := range x.Data {
		x.Data[i] = 0
	}
	return x.Size(), rhs
}

// residualLimit is max(rtol*||b||, atol), the Euclidean residual bound.
func residualLimit(bnorm, rtol, atol float64) float64 {
	return math.Max(rtol*bnorm, atol)
}

func scaleInto(v []*Vector, slot, n int, src *Vector, scale float64) {
	if v[slot] == nil {
		v[slot] = NewVector(n)
	}
	if scale == 0 {
		v[slot].SetAll(0)
		return
	}
	for i := 0; i < n; i++ {
		v[slot].Data[i] = scale * src.Data[i]
	}
}

func generatePlaneRotation(dx, dy float64) (cs, sn float64) {
	if dy == 0 {
		return 1, 0
	}
	if math.Abs(dy) > math.Abs(dx) {
		temp := dx / dy
		sn = 1 / math.Sqrt(1+temp*temp)
		cs = temp * sn
		return cs, sn
	}
	temp := dy / dx
	cs = 1 / math.Sqrt(1+temp*temp)
	sn = temp * cs
	return cs, sn
}

func applyPlaneRotation(dx, dy, cs, sn float64) (float64, float64) {
	return cs*dx + sn*dy, -sn*dx + cs*dy
}

func gmresUpdate(x *Vector, k int, H *DenseMatrix, s *Vector, v []*Vector) {
	y := s.Copy()
	for i := k; i >= 0; i-- {
		pivot := H.At(i, i)
		if pivot == 0 || !isFinite(pivot) {
			panic(fmt.Sprintf("linalg: GMRES: zero Hessenberg pivot at column %d", i))
		}
		y.Data[i] /= pivot
		for j := i - 1; j >= 0; j-- {
			y.Data[j] -= H.At(j, i) * y.Data[i]
		}
	}
	for j := 0; j <= k; j++ {
		x.Add(y.Data[j], v[j])
	}
}
