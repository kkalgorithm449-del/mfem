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

	"mfem.org/goport/fem"
	"mfem.org/goport/mesh"
)

func centerMesh() *mesh.Mesh {
	return &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0, 0, 0},
			{1, 0, 0},
			{1, 1, 0},
			{0, 1, 0},
			{0.5, 0.5, 0},
		},
		ElemGeom: []mesh.Geom{mesh.Triangle, mesh.Triangle, mesh.Triangle, mesh.Triangle},
		ElemAttr: []int{1, 1, 1, 1},
		ElemVerts: [][]int{
			{0, 1, 4},
			{1, 2, 4},
			{2, 3, 4},
			{3, 0, 4},
		},
		BdrGeom:  []mesh.Geom{mesh.Segment, mesh.Segment, mesh.Segment, mesh.Segment},
		BdrAttr:  []int{1, 1, 1, 1},
		BdrVerts: [][]int{{0, 1}, {1, 2}, {2, 3}, {3, 0}},
	}
}

func TestCenterGridFunctionL2Norm(t *testing.T) {
	fs, err := fem.NewH1Space(centerMesh(), 1)
	if err != nil {
		t.Fatal(err)
	}
	g := fem.NewGridFunction(fs)
	// Corners are 0. The center unknown of the Poisson problem is 1/12.
	g.V.Set(4, 1.0/12.0)

	norm, err := L2Norm(g)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(norm) || math.IsInf(norm, 0) || norm <= 0 {
		t.Fatalf("L2 norm = %v, want a positive finite value", norm)
	}
	// Each triangle has area 1/4 and centroid value (0+0+1/12)/3 = 1/36.
	// ||u||^2 = 4 * (1/36)^2 * (1/4) = 1/1296, so ||u|| = 1/36.
	if !closeTo(norm, 1.0/36.0, 1e-12) {
		t.Fatalf("L2 norm = %v, want 1/36", norm)
	}

	local, err := ElementL2Errors(g, func(float64, float64) float64 { return 0 })
	if err != nil {
		t.Fatal(err)
	}
	if len(local) != 4 {
		t.Fatalf("local errors = %d, want 4", len(local))
	}
	for i, v := range local {
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			t.Fatalf("element %d error = %v", i, v)
		}
		if !closeTo(v, 1.0/72.0, 1e-12) {
			t.Fatalf("element %d error = %v, want 1/72", i, v)
		}
	}
}

func TestL2ErrorAgainstKnownFunction(t *testing.T) {
	m := &mesh.Mesh{
		Dim:       2,
		Vertices:  [][3]float64{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
		ElemGeom:  []mesh.Geom{mesh.Triangle},
		ElemAttr:  []int{1},
		ElemVerts: [][]int{{0, 1, 2}},
	}
	fs, err := fem.NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	g := fem.NewGridFunction(fs)
	// Nodal interpolant of x^2: values 0, 1, 0. Centroid value is 1/3,
	// exact centroid value is 1/9, area is 1/2.
	g.V.Set(0, 0)
	g.V.Set(1, 1)
	g.V.Set(2, 0)
	got, err := L2Error(g, func(x, y float64) float64 { return x * x })
	if err != nil {
		t.Fatal(err)
	}
	want := math.Sqrt(2.0 / 81.0)
	if !closeTo(got, want, 1e-12) {
		t.Fatalf("L2 error = %v, want %v", got, want)
	}

	// The interpolant of a linear function is exact at the centroid.
	linear := func(x, y float64) float64 { return 3*x - 2*y + 1 }
	for i, p := range m.Vertices {
		g.V.Set(i, linear(p[0], p[1]))
	}
	got, err = L2Error(g, linear)
	if err != nil {
		t.Fatal(err)
	}
	if !closeTo(got, 0, 1e-12) {
		t.Fatalf("linear L2 error = %v, want 0", got)
	}

	// Constant 1 on the reference triangle has norm sqrt(area) = sqrt(1/2).
	g.SetAll(1)
	got, err = L2Norm(g)
	if err != nil {
		t.Fatal(err)
	}
	if !closeTo(got, math.Sqrt(0.5), 1e-12) {
		t.Fatalf("constant norm = %v, want sqrt(1/2)", got)
	}
}

func TestSquareCentroidL2(t *testing.T) {
	m := &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0, 0, 0},
			{1, 0, 0},
			{1, 1, 0},
			{0, 1, 0},
		},
		ElemGeom:  []mesh.Geom{mesh.Square},
		ElemAttr:  []int{1},
		ElemVerts: [][]int{{0, 1, 2, 3}},
	}
	fs, err := fem.NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	g := fem.NewGridFunction(fs)
	g.SetAll(2)
	got, err := L2Norm(g)
	if err != nil {
		t.Fatal(err)
	}
	if !closeTo(got, 2, 1e-12) {
		t.Fatalf("square constant norm = %v, want 2", got)
	}
	linear := func(x, y float64) float64 { return x + y }
	for i, p := range m.Vertices {
		g.V.Set(i, linear(p[0], p[1]))
	}
	got, err = L2Error(g, linear)
	if err != nil {
		t.Fatal(err)
	}
	if !closeTo(got, 0, 1e-12) {
		t.Fatalf("square linear error = %v, want 0", got)
	}
}

func TestL2NormFlippedTriangle(t *testing.T) {
	m := &mesh.Mesh{
		Dim:       2,
		Vertices:  [][3]float64{{0, 0, 0}, {0, 1, 0}, {1, 0, 0}},
		ElemGeom:  []mesh.Geom{mesh.Triangle},
		ElemAttr:  []int{1},
		ElemVerts: [][]int{{0, 1, 2}},
	}
	fs, err := fem.NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	g := fem.NewGridFunction(fs)
	g.SetAll(1)
	got, err := L2Norm(g)
	if err != nil {
		t.Fatal(err)
	}
	if !closeTo(got, math.Sqrt(0.5), 1e-12) {
		t.Fatalf("flipped norm = %v, want sqrt(1/2)", got)
	}
}
