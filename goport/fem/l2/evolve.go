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

package l2

import (
	"fmt"
	"math"

	"mfem.org/goport/linalg"
)

// cgRelTol is the relative tolerance passed to CG. CG squares this value
// before comparing energies, which is MFEM's free-function convention.
const cgRelTol = 1e-12

// ForwardEuler advances u from time 0 to tFinal for M du/dt = K u.
// K is the upwind advection operator for beta, with inflow boundary value 0.
// Each step solves M w = K u with unpreconditioned CG, then sets u <- u + h w.
// h is dt, shortened on the last step so the clock stops at tFinal.
// A zero time step or a zero final time leaves u unchanged and does not call CG.
// The advection matrix is not symmetric and is never passed to PCG or CG.
func ForwardEuler(s *Space, u *linalg.Vector, beta Velocity, dt, tFinal float64) error {
	if s == nil || u == nil {
		return fmt.Errorf("l2: nil space or solution")
	}
	n := s.TrueVSize()
	if u.Size() != n {
		return fmt.Errorf("l2: solution has %d values for %d dofs", u.Size(), n)
	}
	if err := validSchedule(dt, tFinal); err != nil {
		return err
	}
	if dt == 0 || tFinal == 0 {
		return nil
	}
	mass, err := AssembleMass(s)
	if err != nil {
		return err
	}
	adv, err := AssembleAdvection(s, beta)
	if err != nil {
		return err
	}
	rhs := linalg.NewVector(n)
	w := linalg.NewVector(n)
	t := 0.0
	// Match MFEM example 9: stop within a small fraction of dt of tFinal.
	for t < tFinal-1e-8*dt {
		h := dt
		if t+h > tFinal {
			h = tFinal - t
		}
		if h <= 0 {
			break
		}
		if err := eulerStep(mass, adv, u, rhs, w, h); err != nil {
			return err
		}
		t += h
	}
	return nil
}

// L2Norm is sqrt(u·M u), the L2 norm of the discontinuous finite element function.
func L2Norm(s *Space, u *linalg.Vector) (float64, error) {
	if s == nil || u == nil {
		return 0, fmt.Errorf("l2: nil space or solution")
	}
	if u.Size() != s.TrueVSize() {
		return 0, fmt.Errorf("l2: solution has %d values for %d dofs", u.Size(), s.TrueVSize())
	}
	mass, err := AssembleMass(s)
	if err != nil {
		return 0, err
	}
	mu := linalg.NewVector(u.Size())
	mass.Mult(u, mu)
	energy := u.Dot(mu)
	if math.IsNaN(energy) || math.IsInf(energy, 0) {
		return 0, fmt.Errorf("l2: L2 energy is not finite")
	}
	// A few ulps below zero is roundoff in the mass quadratic form.
	if energy < 0 {
		if energy < -1e-12 {
			return 0, fmt.Errorf("l2: L2 energy %g is negative", energy)
		}
		energy = 0
	}
	return math.Sqrt(energy), nil
}

func validSchedule(dt, tFinal float64) error {
	if math.IsNaN(dt) || math.IsInf(dt, 0) || dt < 0 {
		return fmt.Errorf("l2: time step %g is not valid", dt)
	}
	if math.IsNaN(tFinal) || math.IsInf(tFinal, 0) || tFinal < 0 {
		return fmt.Errorf("l2: final time %g is not valid", tFinal)
	}
	return nil
}

// eulerStep solves M w = K u and sets u <- u + dt w.
// CG is applied only to the SPD mass matrix.
func eulerStep(mass, adv *linalg.SparseMatrix, u, rhs, w *linalg.Vector, dt float64) error {
	adv.Mult(u, rhs)
	maxIter := 4 * mass.Height()
	if maxIter < 50 {
		maxIter = 50
	}
	_, converged := linalg.CG(mass, rhs, w, 0, maxIter, cgRelTol, 0)
	if !converged {
		return fmt.Errorf("l2: mass solve did not converge")
	}
	u.Add(dt, w)
	return nil
}
