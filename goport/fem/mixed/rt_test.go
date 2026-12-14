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

	"mfem.org/goport/mesh"
)

func TestRT0ReferenceNormalsAndDiv(t *testing.T) {
	el := NewRT0Triangle()
	if el.NDof() != 3 {
		t.Fatalf("NDof = %d, want 3", el.NDof())
	}
	normals := el.FaceNormals()
	tangents := elTangents()
	want := [3][2]float64{{0, -1}, {1, 1}, {-1, 0}}
	for k := 0; k < 3; k++ {
		turned := [2]float64{tangents[k][1], -tangents[k][0]}
		if normals[k] != turned || normals[k] != want[k] {
			t.Fatalf("normal %d = %v, clockwise turn of %v is %v, MFEM nk is %v", k, normals[k], tangents[k], turned, want[k])
		}
		// The normal points out of the reference triangle: away from the centroid.
		xi, eta, err := edgePoint(k, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		mid := ReferenceTriangle().Map(xi, eta)
		centroid := [2]float64{1.0 / 3.0, 1.0 / 3.0}
		inward := [2]float64{centroid[0] - mid[0], centroid[1] - mid[1]}
		if dot(normals[k], inward) >= 0 {
			t.Fatalf("normal %d %v does not point outward from midpoint %v", k, normals[k], mid)
		}
	}

	points := [][2]float64{{0, 0}, {1, 0}, {0, 1}, {0.2, 0.15}, {1.0 / 3.0, 1.0 / 3.0}}
	for _, p := range points {
		got := el.DivShape(p[0], p[1])
		if got != [3]float64{2, 2, 2} {
			t.Fatalf("DivShape(%v) = %v, want [2 2 2]", p, got)
		}
	}

	// One flux dof per edge: φ_j · n_k = δ_jk at the edge midpoint.
	for k := 0; k < 3; k++ {
		xi, eta, err := edgePoint(k, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		shape := el.VShape(xi, eta)
		for j := 0; j < 3; j++ {
			got := dot(shape[j], normals[k])
			wantDot := 0.0
			if j == k {
				wantDot = 1
			}
			if math.Abs(got-wantDot) > 1e-14 {
				t.Fatalf("φ_%d · n_%d = %v, want %v", j, k, got, wantDot)
			}
		}
		u := func(x, y float64) [2]float64 { return el.VShape(x, y)[k] }
		for _, p := range points {
			if math.Abs(divFD(u, p[0], p[1], 1e-4)-2) > 1e-8 {
				t.Fatalf("basis %d divergence at %v is not the constant 2", k, p)
			}
		}
	}
}

func TestClosedTriangleDivergenceTheorem(t *testing.T) {
	// The sum of the outward fluxes on a closed triangle equals the integral
	// of the divergence. The divergence is constant, so that integral is the
	// area times div.
	el := NewRT0Triangle()
	fromMesh := meshTriangle(t)
	cases := []struct {
		name string
		tri  Triangle
		coef [3]float64
	}{
		{"reference basis 0", ReferenceTriangle(), [3]float64{1, 0, 0}},
		{"reference basis 1", ReferenceTriangle(), [3]float64{0, 1, 0}},
		{"reference basis 2", ReferenceTriangle(), [3]float64{0, 0, 1}},
		{"reference mix", ReferenceTriangle(), [3]float64{0.3, -0.7, 0.2}},
		{"skew", Triangle{V: [3][2]float64{{0, 0}, {2, 0.5}, {0.25, 1.5}}}, [3]float64{1.5, -0.25, 0.8}},
		{"clockwise", Triangle{V: [3][2]float64{{0, 0}, {0, 1}, {1, 0}}}, [3]float64{0.4, 0.4, -0.2}},
		{"mesh", fromMesh, [3]float64{-0.5, 1.25, 0.3}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			div, err := el.PhysicalDiv(tc.tri, tc.coef)
			if err != nil {
				t.Fatal(err)
			}
			cx := (tc.tri.V[0][0] + tc.tri.V[1][0] + tc.tri.V[2][0]) / 3
			cy := (tc.tri.V[0][1] + tc.tri.V[1][1] + tc.tri.V[2][1]) / 3
			u := func(x, y float64) [2]float64 {
				v, err := el.ValueAt(tc.tri, x, y, tc.coef)
				if err != nil {
					t.Fatalf("ValueAt: %v", err)
				}
				return v
			}
			for _, p := range [][2]float64{{cx, cy}, {0.8*cx + 0.2*tc.tri.V[0][0], 0.8*cy + 0.2*tc.tri.V[0][1]}} {
				got := divFD(u, p[0], p[1], 1e-4)
				if math.Abs(got-div) > 1e-8 {
					t.Fatalf("divergence at %v = %v, want constant %v", p, got, div)
				}
			}
			fluxes, err := el.OutwardFluxes(tc.tri, tc.coef)
			if err != nil {
				t.Fatal(err)
			}
			var sum float64
			for _, f := range fluxes {
				sum += f
			}
			integral := tc.tri.Area() * div
			if math.Abs(sum-integral) > 1e-10 {
				t.Fatalf("sum of outward fluxes = %v, integral of divergence (area*div) = %v", sum, integral)
			}
		})
	}
}

func TestRT0RejectsBadGeometry(t *testing.T) {
	el := NewRT0Triangle()
	flat := Triangle{V: [3][2]float64{{0, 0}, {1, 0}, {2, 0}}}
	if _, err := el.PhysicalDiv(flat, [3]float64{1, 0, 0}); err == nil {
		t.Fatal("degenerate triangle was accepted")
	}
	if _, err := el.OutwardFlux(ReferenceTriangle(), [3]float64{}, 3); err == nil {
		t.Fatal("edge 3 was accepted")
	}
	if _, err := TriangleOf(nil, 0); err == nil {
		t.Fatal("nil mesh was accepted")
	}
	square := &mesh.Mesh{
		Dim:       2,
		Vertices:  [][3]float64{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
		ElemGeom:  []mesh.Geom{mesh.Square},
		ElemVerts: [][]int{{0, 1, 2, 3}},
	}
	if _, err := TriangleOf(square, 0); err == nil {
		t.Fatal("square element was accepted")
	}
}

func meshTriangle(t *testing.T) Triangle {
	t.Helper()
	m := &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0.2, -0.4, 0},
			{1.7, 0.3, 0},
			{0.4, 1.4, 0},
		},
		ElemGeom:  []mesh.Geom{mesh.Triangle},
		ElemVerts: [][]int{{0, 1, 2}},
	}
	tri, err := TriangleOf(m, 0)
	if err != nil {
		t.Fatal(err)
	}
	return tri
}

func elTangents() [3][2]float64 { return NewNDTriangle().Tangents() }
