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
	"testing"

	"mfem.org/goport/fem"
	"mfem.org/goport/mesh"
)

func oneTriangle() *mesh.Mesh {
	return &mesh.Mesh{
		Dim: 2,
		Vertices: [][3]float64{
			{0, 0, 0},
			{1, 0, 0},
			{0, 1, 0},
		},
		ElemGeom:  []mesh.Geom{mesh.Triangle},
		ElemAttr:  []int{1},
		ElemVerts: [][]int{{0, 1, 2}},
		BdrGeom:   []mesh.Geom{mesh.Segment, mesh.Segment, mesh.Segment},
		BdrAttr:   []int{1, 1, 1},
		BdrVerts:  [][]int{{0, 1}, {1, 2}, {2, 0}},
	}
}

func cloneMesh(m *mesh.Mesh) *mesh.Mesh {
	out := *m
	out.Vertices = append([][3]float64(nil), m.Vertices...)
	out.ElemGeom = append([]mesh.Geom(nil), m.ElemGeom...)
	out.ElemAttr = append([]int(nil), m.ElemAttr...)
	out.ElemVerts = make([][]int, len(m.ElemVerts))
	for i, v := range m.ElemVerts {
		out.ElemVerts[i] = append([]int(nil), v...)
	}
	out.BdrGeom = append([]mesh.Geom(nil), m.BdrGeom...)
	out.BdrAttr = append([]int(nil), m.BdrAttr...)
	out.BdrVerts = make([][]int, len(m.BdrVerts))
	for i, v := range m.BdrVerts {
		out.BdrVerts[i] = append([]int(nil), v...)
	}
	return &out
}

func TestProlongateOneTriangle(t *testing.T) {
	coarseMesh := oneTriangle()
	fs, err := fem.NewH1Space(coarseMesh, 1)
	if err != nil {
		t.Fatal(err)
	}
	g := fem.NewGridFunction(fs)
	g.V.Set(0, 1)
	g.V.Set(1, 3)
	g.V.Set(2, 5)

	fine := cloneMesh(coarseMesh)
	if err := fine.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if fine.NE() != 4 || fine.NV() != 6 {
		t.Fatalf("refined mesh has %d elements and %d vertices", fine.NE(), fine.NV())
	}

	out, err := ProlongateH1Order1(g, fine)
	if err != nil {
		t.Fatal(err)
	}
	if out.V.Size() != 6 {
		t.Fatalf("fine grid function size = %d", out.V.Size())
	}
	// Coarse vertices keep their values.
	for i, want := range []float64{1, 3, 5} {
		if !closeTo(out.V.At(i), want, 0) {
			t.Fatalf("coarse vertex %d = %v, want %v", i, out.V.At(i), want)
		}
	}
	// Each new vertex is an edge midpoint and takes the endpoint average.
	type edge struct {
		a, b int
		avg  float64
	}
	edges := []edge{{0, 1, 2}, {1, 2, 4}, {2, 0, 3}}
	seen := map[int]bool{}
	for _, e := range edges {
		mid := midpoint(coarseMesh.Vertices[e.a], coarseMesh.Vertices[e.b])
		idx, err := findVertex(fine.Vertices, mid, vertexMatchTol)
		if err != nil || idx < 3 {
			t.Fatalf("midpoint of %d-%d -> %d, %v", e.a, e.b, idx, err)
		}
		if !closeTo(out.V.At(idx), e.avg, 1e-12) {
			t.Fatalf("midpoint %d-%d value = %v, want %v", e.a, e.b, out.V.At(idx), e.avg)
		}
		seen[idx] = true
	}
	if len(seen) != 3 {
		t.Fatalf("matched %d midpoints", len(seen))
	}

	// A linear function is reproduced at the new vertices.
	linear := func(x, y float64) float64 { return 2 + 3*x + 4*y }
	for i, p := range coarseMesh.Vertices {
		g.V.Set(i, linear(p[0], p[1]))
	}
	out, err = ProlongateH1Order1(g, fine)
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range fine.Vertices {
		want := linear(p[0], p[1])
		if !closeTo(out.V.At(i), want, 1e-12) {
			t.Fatalf("fine vertex %d = %v, linear value %v", i, out.V.At(i), want)
		}
	}
}

func TestProlongateRejectsSecondRefinement(t *testing.T) {
	coarseMesh := oneTriangle()
	fs, err := fem.NewH1Space(coarseMesh, 1)
	if err != nil {
		t.Fatal(err)
	}
	g := fem.NewGridFunction(fs)
	g.SetAll(1)
	fine := cloneMesh(coarseMesh)
	if err := fine.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if err := fine.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if _, err := ProlongateH1Order1(g, fine); err == nil {
		t.Fatal("two refinements were accepted as one")
	}
}
