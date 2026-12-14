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
	"fmt"
	"math"
)

// NewtonStep is one undamped scalar Newton update
//
//	x <- x - (F(x) - b) / F'(x)
//
// NonlinearForm in fem/nonlinearform.cpp is the residual operator of that
// iteration: Mult evaluates F and GetGradient evaluates F'. The vector loop
// that applies the update is NewtonSolver::Mult in linalg/solvers.cpp,
//
//	x <- x - c_scale * [DF(x)]^{-1} (F(x) - b)
//
// with c_scale = 1 when no line search shrinks the step. NewtonStep is that
// update for one unknown. It does not assemble or run a NonlinearForm.
func NewtonStep(x, b float64, f, df func(float64) float64) (float64, error) {
	if f == nil || df == nil {
		return x, fmt.Errorf("algorithms: Newton residual and derivative are required")
	}
	den := df(x)
	if den == 0 || math.IsNaN(den) || math.IsInf(den, 0) {
		return x, fmt.Errorf("algorithms: Newton derivative is not finite and nonzero")
	}
	r := f(x) - b
	if math.IsNaN(r) || math.IsInf(r, 0) {
		return x, fmt.Errorf("algorithms: Newton residual is not finite")
	}
	next := x - r/den
	if math.IsNaN(next) || math.IsInf(next, 0) {
		return x, fmt.Errorf("algorithms: Newton step is not finite")
	}
	return next, nil
}

// Newton repeats NewtonStep until |F(x)-b| <= tol or maxIter updates have
// been taken. The residual is measured before each update, matching the
// stop test at the top of NewtonSolver::Mult. converged is false when the
// iteration budget runs out above tol. A zero derivative returns an error
// instead of a fabricated step.
func Newton(x, b, tol float64, maxIter int, f, df func(float64) float64) (xn float64, iters int, converged bool, err error) {
	if f == nil || df == nil {
		return x, 0, false, fmt.Errorf("algorithms: Newton residual and derivative are required")
	}
	if maxIter < 0 {
		return x, 0, false, fmt.Errorf("algorithms: Newton maxIter is negative")
	}
	for iters = 0; iters < maxIter; iters++ {
		r := f(x) - b
		if math.IsNaN(r) || math.IsInf(r, 0) {
			return x, iters, false, fmt.Errorf("algorithms: Newton residual is not finite")
		}
		if math.Abs(r) <= tol {
			return x, iters, true, nil
		}
		x, err = NewtonStep(x, b, f, df)
		if err != nil {
			return x, iters, false, err
		}
	}
	r := f(x) - b
	if math.IsNaN(r) || math.IsInf(r, 0) {
		return x, iters, false, fmt.Errorf("algorithms: Newton residual is not finite")
	}
	return x, iters, math.Abs(r) <= tol, nil
}
