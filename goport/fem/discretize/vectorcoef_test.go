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

package discretize

import "testing"

func TestConstantVectorEval(t *testing.T) {
	c := ConstantVector{Value: [3]float64{0, 1, 0}}
	var q VectorCoefficient = c
	got := q.Eval(1, 2, 3, 2)
	want := [3]float64{0, 1, 0}
	if got != want {
		t.Fatalf("constant vector at t=2: got %v", got)
	}
}

func TestTimedCoefficientEval(t *testing.T) {
	c := TimedCoefficient{F: func(x, y, z, t float64) float64 { return t * x }}
	got := c.Eval(2, 0, 0, 3)
	if got != 6 {
		t.Fatalf("t*x at (2,0,0) t=3: got %v want 6", got)
	}
}

func TestFunctionVectorEval(t *testing.T) {
	f := FunctionVector{F: func(x, y, z, t float64) [3]float64 {
		return [3]float64{t * x, y, z}
	}}
	var q VectorCoefficient = f
	got := q.Eval(2, 4, 5, 3)
	want := [3]float64{6, 4, 5}
	if got != want {
		t.Fatalf("function vector: got %v", got)
	}
}

func TestOrder1TriangleDomainLoads(t *testing.T) {
	s, err := NewH1Space(refTri(), 1)
	if err != nil {
		t.Fatal(err)
	}
	T := mustMap(t, s, 0)

	load, err := AssembleVectorDomainLoad(T, ConstantVector{Value: [3]float64{0, 1, 0}}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(load) != 9 {
		t.Fatalf("vector load length %d", len(load))
	}
	for i := 0; i < 3; i++ {
		near(t, load[i], 0, 1e-12, "vx")
		near(t, load[3+i], 1.0/6.0, 1e-12, "vy")
		near(t, load[6+i], 0, 1e-12, "vz")
	}

	// Q = (0, t, 0) at t=2 is (0, 2, 0), so each y-basis integral doubles.
	fv := FunctionVector{F: func(x, y, z, t float64) [3]float64 {
		return [3]float64{0, t, 0}
	}}
	load, err = AssembleVectorDomainLoad(T, fv, 2)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		near(t, load[3+i], 1.0/3.0, 1e-12, "timed vy")
	}

	timed := TimedCoefficient{F: func(x, y, z, t float64) float64 { return t * x }}
	scal, err := AssembleTimedDomainLoad(T, timed, 3)
	if err != nil {
		t.Fatal(err)
	}
	// ∫ x φ = (1/24, 1/12, 1/24), so ∫ 3x φ is three times that.
	want := []float64{3.0 / 24.0, 3.0 / 12.0, 3.0 / 24.0}
	if len(scal) != len(want) {
		t.Fatalf("timed load length %d", len(scal))
	}
	for i, w := range want {
		near(t, scal[i], w, 1e-12, "timed load")
	}

	if _, err := AssembleVectorDomainLoad(nil, ConstantVector{Value: [3]float64{0, 1, 0}}, 2); err == nil {
		t.Fatal("nil triangle accepted")
	}
	if _, err := AssembleVectorDomainLoad(T, nil, 2); err == nil {
		t.Fatal("nil vector coefficient accepted")
	}
	if _, err := AssembleTimedDomainLoad(T, TimedCoefficient{}, 3); err == nil {
		t.Fatal("nil timed coefficient accepted")
	}
	sq, err := NewH1Space(refSquare(), 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AssembleVectorDomainLoad(mustMap(t, sq, 0), ConstantVector{Value: [3]float64{0, 1, 0}}, 2); err == nil {
		t.Fatal("square accepted for triangle shapes")
	}
	if _, err := AssembleTimedDomainLoad(mustMap(t, sq, 0), timed, 3); err == nil {
		t.Fatal("square accepted for timed triangle load")
	}
}
