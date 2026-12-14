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
)

func TestNewtonStepSqrt2(t *testing.T) {
	// One step of F(x) = x^2 - 2 from x = 1 lands on 1.5.
	f := func(x float64) float64 { return x*x - 2 }
	df := func(x float64) float64 { return 2 * x }
	got, err := NewtonStep(1, 0, f, df)
	if err != nil {
		t.Fatal(err)
	}
	if !closeTo(got, 1.5, 0) {
		t.Fatalf("Newton step = %v, want 1.5", got)
	}

	// A second step moves toward sqrt(2): 1.5 - (2.25-2)/3 = 1.5 - 1/12.
	next, err := NewtonStep(got, 0, f, df)
	if err != nil {
		t.Fatal(err)
	}
	if !closeTo(next, 1.5-1.0/12.0, 1e-15) {
		t.Fatalf("second step = %v, want %v", next, 1.5-1.0/12.0)
	}

	xn, iters, converged, err := Newton(1, 0, 1e-14, 8, f, df)
	if err != nil {
		t.Fatal(err)
	}
	if !converged {
		t.Fatalf("Newton did not converge in %d iterations, x = %v", iters, xn)
	}
	if !closeTo(xn, math.Sqrt(2), 1e-12) {
		t.Fatalf("Newton root = %v, want sqrt(2)", xn)
	}
}

func TestNewtonStepRejectsZeroDerivative(t *testing.T) {
	_, err := NewtonStep(0, 0, func(float64) float64 { return 1 }, func(float64) float64 { return 0 })
	if err == nil {
		t.Fatal("zero derivative was accepted")
	}
	_, _, converged, err := Newton(0, 0, 1e-8, 3, func(float64) float64 { return 1 }, func(float64) float64 { return 0 })
	if err == nil || converged {
		t.Fatal("zero derivative reported a converged Newton solve")
	}
}
