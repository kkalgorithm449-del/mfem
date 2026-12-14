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

package mixed

import (
	"math"
	"testing"
)

func TestNDConstantTangent(t *testing.T) {
	// A constant tangent along one edge is 1 on that edge's dof, and the
	// curl of each basis function is constant. The positive tangent is the
	// reference edge vector: (1,0), (-1,1), (0,-1).
	el := NewNDTriangle()
	ref := ReferenceTriangle()
	if el.NDof() != 3 {
		t.Fatalf("NDof = %d, want 3", el.NDof())
	}
	tangents := el.Tangents()
	wantT := [3][2]float64{{1, 0}, {-1, 1}, {0, -1}}
	samples := []float64{0, 0.25, 0.5, 0.75, 1}
	points := [][2]float64{{0, 0}, {0.2, 0.3}, {0.5, 0.1}, {1.0 / 3.0, 1.0 / 3.0}, {0, 1}}
	for k := 0; k < 3; k++ {
		if tangents[k] != wantT[k] {
			t.Fatalf("tangent %d = %v, want %v", k, tangents[k], wantT[k])
		}
		for _, s := range samples {
			xi, eta, err := edgePoint(k, s)
			if err != nil {
				t.Fatal(err)
			}
			shape := el.VShape(xi, eta)
			for j := 0; j < 3; j++ {
				got := dot(shape[j], tangents[k])
				want := 0.0
				if j == k {
					want = 1
				}
				if math.Abs(got-want) > 1e-14 {
					t.Fatalf("at s=%v on edge %d, φ_%d · t = %v, want %v", s, k, j, got, want)
				}
			}
		}
		// The same constant, as a vector field parallel to the positive
		// tangent and scaled so the tangential integral is 1.
		scale := dot(tangents[k], tangents[k])
		constant := [2]float64{tangents[k][0] / scale, tangents[k][1] / scale}
		dof, err := el.TangentialDOF(ref, k, func(x, y float64) [2]float64 { return constant })
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(dof-1) > 1e-12 {
			t.Fatalf("constant tangent on edge %d has dof %v, want 1", k, dof)
		}
		projected, err := el.Project(ref, func(x, y float64) [2]float64 {
			return el.VShape(x, y)[k]
		})
		if err != nil {
			t.Fatal(err)
		}
		for j := 0; j < 3; j++ {
			want := 0.0
			if j == k {
				want = 1
			}
			if math.Abs(projected[j]-want) > 1e-12 {
				t.Fatalf("basis %d projects to %v", k, projected)
			}
		}
		for _, p := range points {
			if el.CurlShape(p[0], p[1]) != [3]float64{2, 2, 2} {
				t.Fatalf("CurlShape(%v) = %v, want [2 2 2]", p, el.CurlShape(p[0], p[1]))
			}
			u := func(x, y float64) [2]float64 { return el.VShape(x, y)[k] }
			if math.Abs(curlFD(u, p[0], p[1], 1e-4)-2) > 1e-8 {
				t.Fatalf("basis %d curl at %v is not the constant 2", k, p)
			}
		}
	}
	if _, err := el.TangentialDOF(ref, 0, nil); err == nil {
		t.Fatal("nil vector field was accepted")
	}
}

func TestNDGradientCurlFree(t *testing.T) {
	// A nodal hat gradient, projected onto the edges by tangential integrals,
	// has curl 0. The hats are λ0=1-x-y, λ1=x, λ2=y.
	el := NewNDTriangle()
	ref := ReferenceTriangle()
	// Endpoint differences λ(head) - λ(tail) for the positive edge direction.
	// Vertex values of hat i are the identity, so the dofs are the oriented
	// incidence matrix of the triangle.
	want := [3][3]float64{
		{-1, 0, 1},
		{1, -1, 0},
		{0, 1, -1},
	}
	grads := [3][2]float64{{-1, -1}, {1, 0}, {0, 1}}
	for i, g := range grads {
		coef, err := el.Project(ref, func(x, y float64) [2]float64 { return g })
		if err != nil {
			t.Fatal(err)
		}
		for k := 0; k < 3; k++ {
			if math.Abs(coef[k]-want[i][k]) > 1e-12 {
				t.Fatalf("hat %d dof %d = %v, want %v", i, k, coef[k], want[i][k])
			}
		}
		curl, err := el.PhysicalCurl(ref, coef)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(curl) > 1e-10 {
			t.Fatalf("hat %d reference curl = %v, want 0 within 1e-10", i, curl)
		}
		u := func(x, y float64) [2]float64 { return el.Value(x, y, coef) }
		if math.Abs(curlFD(u, 1.0/3.0, 1.0/3.0, 1e-4)) > 1e-10 {
			t.Fatalf("hat %d reconstructed curl = %v, want 0 within 1e-10", i, curlFD(u, 1.0/3.0, 1.0/3.0, 1e-4))
		}
	}

	skew := Triangle{V: [3][2]float64{{0, 0}, {2, -0.3}, {0.4, 1.7}}}
	for i := 0; i < 3; i++ {
		g := physicalHatGrad(skew, i)
		coef, err := el.Project(skew, func(x, y float64) [2]float64 { return g })
		if err != nil {
			t.Fatal(err)
		}
		curl, err := el.PhysicalCurl(skew, coef)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(curl) > 1e-10 {
			t.Fatalf("hat %d physical curl = %v, want 0 within 1e-10", i, curl)
		}
		u := func(x, y float64) [2]float64 {
			v, err := el.ValueAt(skew, x, y, coef)
			if err != nil {
				t.Fatalf("ValueAt: %v", err)
			}
			return v
		}
		cx := (skew.V[0][0] + skew.V[1][0] + skew.V[2][0]) / 3
		cy := (skew.V[0][1] + skew.V[1][1] + skew.V[2][1]) / 3
		if math.Abs(curlFD(u, cx, cy, 1e-4)) > 1e-10 {
			t.Fatalf("hat %d physical reconstructed curl = %v, want 0 within 1e-10", i, curlFD(u, cx, cy, 1e-4))
		}
	}
}

func TestNDPreservesTangentialDOF(t *testing.T) {
	el := NewNDTriangle()
	tri := Triangle{V: [3][2]float64{{0.2, -0.4}, {1.7, 0.3}, {0.4, 1.4}}}
	for k := 0; k < 3; k++ {
		coef := [3]float64{}
		coef[k] = 1
		for j := 0; j < 3; j++ {
			dof, err := el.TangentialDOF(tri, j, func(x, y float64) [2]float64 {
				v, err := el.ValueAt(tri, x, y, coef)
				if err != nil {
					t.Fatalf("ValueAt: %v", err)
				}
				return v
			})
			if err != nil {
				t.Fatal(err)
			}
			want := 0.0
			if j == k {
				want = 1
			}
			if math.Abs(dof-want) > 1e-12 {
				t.Fatalf("physical basis %d dof on edge %d = %v, want %v", k, j, dof, want)
			}
		}
	}
}

// physicalHatGrad is J^{-T} times the reference gradient of nodal hat i.
func physicalHatGrad(tri Triangle, i int) [2]float64 {
	c0 := [2]float64{tri.V[1][0] - tri.V[0][0], tri.V[1][1] - tri.V[0][1]}
	c1 := [2]float64{tri.V[2][0] - tri.V[0][0], tri.V[2][1] - tri.V[0][1]}
	det := c0[0]*c1[1] - c1[0]*c0[1]
	var g [2]float64
	switch i {
	case 0:
		g = [2]float64{-1, -1}
	case 1:
		g = [2]float64{1, 0}
	default:
		g = [2]float64{0, 1}
	}
	return [2]float64{
		(c1[1]*g[0] - c0[1]*g[1]) / det,
		(-c1[0]*g[0] + c0[0]*g[1]) / det,
	}
}
