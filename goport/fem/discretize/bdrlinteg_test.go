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

import (
	"math"
	"testing"

	"mfem.org/goport/mesh"
)

func vectorSum(v interface {
	Size() int
	At(int) float64
}) float64 {
	s := 0.0
	for i := 0; i < v.Size(); i++ {
		s += v.At(i)
	}
	return s
}

func withBoundary(m *mesh.Mesh, geom mesh.Geom, attr []int, verts [][]int) *mesh.Mesh {
	m.BdrGeom = make([]mesh.Geom, len(verts))
	for i := range m.BdrGeom {
		m.BdrGeom[i] = geom
	}
	m.BdrAttr = append([]int(nil), attr...)
	m.BdrVerts = verts
	return m
}

func TestBoundaryLoadSquarePerimeter(t *testing.T) {
	m := withBoundary(refSquare(), mesh.Segment, []int{1, 1, 1, 1}, [][]int{
		{0, 1}, {1, 2}, {2, 3}, {3, 0},
	})
	s, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	marker := []int{1}
	v, err := AssembleBoundaryLoad(s, marker, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	if v.Size() != 4 {
		t.Fatalf("size %d", v.Size())
	}
	for i := 0; i < 4; i++ {
		near(t, v.At(i), 1, 1e-12, "square corner")
	}
	near(t, vectorSum(v), 4, 1e-12, "square perimeter")

	// A nonzero marker value other than 1 still includes the attribute.
	v, err = AssembleBoundaryLoad(s, []int{2}, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	near(t, vectorSum(v), 4, 1e-12, "nonzero marker")

	// Vertical edges have dx/dξ = 0. Dropping them would make the perimeter 2.
	v, err = AssembleBoundaryLoad(s, []int{0}, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	near(t, vectorSum(v), 0, 0, "excluded boundary")
}

func TestBoundaryLoadTrianglePerimeter(t *testing.T) {
	m := withBoundary(refTri(), mesh.Segment, []int{1, 1, 1}, [][]int{
		{0, 1}, {1, 2}, {2, 0},
	})
	s, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err := AssembleBoundaryLoad(s, []int{1}, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	// Edges of length 1, √2, and 1. Each endpoint receives half of its edges.
	half := math.Sqrt2 / 2
	near(t, v.At(0), 1, 1e-12, "vertex 0")
	near(t, v.At(1), 0.5+half, 1e-12, "vertex 1")
	near(t, v.At(2), 0.5+half, 1e-12, "vertex 2")
	near(t, vectorSum(v), 2+math.Sqrt2, 1e-12, "triangle perimeter")
}

func TestBoundaryLoadDiagonalAndShifted(t *testing.T) {
	// Only the hypotenuse is marked. Its length is √2, split equally.
	m := withBoundary(refTri(), mesh.Segment, []int{1, 2, 1}, [][]int{
		{0, 1}, {1, 2}, {2, 0},
	})
	s, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err := AssembleBoundaryLoad(s, []int{0, 1}, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	near(t, v.At(0), 0, 0, "off diagonal")
	near(t, v.At(1), math.Sqrt2/2, 1e-12, "diagonal start")
	near(t, v.At(2), math.Sqrt2/2, 1e-12, "diagonal end")
	near(t, vectorSum(v), math.Sqrt2, 1e-12, "diagonal length")

	// Reversed orientation keeps a positive length on each endpoint.
	rev := withBoundary(refTri(), mesh.Segment, []int{1}, [][]int{{2, 1}})
	rs, err := NewH1Space(rev, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err = AssembleBoundaryLoad(rs, []int{1}, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	near(t, v.At(1), math.Sqrt2/2, 1e-12, "reversed end")
	near(t, v.At(2), math.Sqrt2/2, 1e-12, "reversed start")

	// Physical x on the edge from (1,0) to (2,0): ∫_1^2 x dx = 3/2.
	shifted := meshOf(2, mesh.Triangle, [][3]float64{{1, 0, 0}, {2, 0, 0}, {1, 1, 0}}, [][]int{{0, 1, 2}})
	shifted = withBoundary(shifted, mesh.Segment, []int{1}, [][]int{{0, 1}})
	ss, err := NewH1Space(shifted, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err = AssembleBoundaryLoad(ss, []int{1}, FunctionCoefficient{F: func(x, y, z float64) float64 {
		return x
	}})
	if err != nil {
		t.Fatal(err)
	}
	// x = 1+ξ. ∫ (1+ξ)(1-ξ) dξ = 2/3 at the first vertex, ∫ (1+ξ)ξ dξ = 5/6 at the second.
	near(t, v.At(0), 2.0/3.0, 1e-12, "shifted first")
	near(t, v.At(1), 5.0/6.0, 1e-12, "shifted second")
	near(t, v.At(2), 0, 0, "shifted interior vertex")
	near(t, vectorSum(v), 1.5, 1e-12, "shifted int x")
}

func TestBoundaryLoadInteriorVertex(t *testing.T) {
	m := withBoundary(centerMesh(), mesh.Segment, []int{1, 1, 1, 1}, [][]int{
		{0, 1}, {1, 2}, {2, 3}, {3, 0},
	})
	s, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err := AssembleBoundaryLoad(s, []int{1}, ConstantCoefficient{Value: 2})
	if err != nil {
		t.Fatal(err)
	}
	if v.Size() != 5 {
		t.Fatalf("size %d", v.Size())
	}
	for i := 0; i < 4; i++ {
		near(t, v.At(i), 2, 1e-12, "boundary vertex")
	}
	near(t, v.At(4), 0, 0, "interior")
	near(t, vectorSum(v), 8, 1e-12, "twice the perimeter")
}

func TestBoundaryLoadTetFaces(t *testing.T) {
	faces := [][]int{{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}}
	m := withBoundary(refTet(), mesh.Triangle, []int{1, 1, 1, 1}, faces)
	s, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err := AssembleBoundaryLoad(s, []int{1}, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	// Three right triangles of area 1/2 and one face of area √3/2.
	near(t, vectorSum(v), (3+math.Sqrt(3))/2, 1e-12, "tet surface")

	// The face in the plane x=0 has area 1/2. A map that ignores y or z drops it.
	one := withBoundary(refTet(), mesh.Triangle, []int{1, 2, 2, 2}, faces)
	os, err := NewH1Space(one, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err = AssembleBoundaryLoad(os, []int{1, 0}, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	near(t, vectorSum(v), 0.5, 1e-12, "x=0 face")

	// Slanted face, vertices (1,0,0), (0,1,0), (0,0,1), area √3/2.
	slanted := withBoundary(refTet(), mesh.Triangle, []int{2, 2, 2, 1}, faces)
	ss, err := NewH1Space(slanted, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err = AssembleBoundaryLoad(ss, []int{1, 0}, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	near(t, vectorSum(v), math.Sqrt(3)/2, 1e-12, "slanted face")

	// Scaled triangle in the xy plane: vertices (0,0,0), (2,0,0), (0,3,0), area 3.
	scaled := meshOf(3, mesh.Tetrahedron, [][3]float64{
		{0, 0, 0}, {2, 0, 0}, {0, 3, 0}, {0, 0, 1},
	}, [][]int{{0, 1, 2, 3}})
	scaled = withBoundary(scaled, mesh.Triangle, []int{1}, [][]int{{0, 1, 2}})
	sc, err := NewH1Space(scaled, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err = AssembleBoundaryLoad(sc, []int{1}, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	near(t, vectorSum(v), 3, 1e-12, "scaled face")
	for i := 0; i < 3; i++ {
		near(t, v.At(i), 1, 1e-12, "scaled vertex")
	}
	near(t, v.At(3), 0, 0, "opposite vertex")
}

func TestBoundaryLoadRejects(t *testing.T) {
	m := withBoundary(refSquare(), mesh.Segment, []int{1, 1, 1, 1}, [][]int{
		{0, 1}, {1, 2}, {2, 3}, {3, 0},
	})
	s, err := NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AssembleBoundaryLoad(nil, nil, ConstantCoefficient{Value: 1}); err == nil {
		t.Fatal("nil space accepted")
	}
	if _, err := AssembleBoundaryLoad(s, nil, ConstantCoefficient{Value: 1}); err == nil {
		t.Fatal("short marker accepted")
	}
	if _, err := AssembleBoundaryLoad(s, []int{1, 0}, ConstantCoefficient{Value: 1}); err == nil {
		t.Fatal("long marker accepted")
	}
	if _, err := AssembleBoundaryLoad(s, []int{1}, nil); err == nil {
		t.Fatal("nil coefficient accepted")
	}
	s2, err := NewH1Space(refTri(), 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AssembleBoundaryLoad(s2, []int{}, ConstantCoefficient{Value: 1}); err == nil {
		t.Fatal("order 2 accepted")
	}

	cube := withBoundary(refCube(), mesh.Square, []int{1}, [][]int{{0, 1, 2, 3}})
	cs, err := NewH1Space(cube, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AssembleBoundaryLoad(cs, []int{1}, ConstantCoefficient{Value: 1}); err == nil {
		t.Fatal("square boundary accepted")
	}

	// No boundary: the marker is empty and the load is zero.
	plain, err := NewH1Space(refTri(), 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err := AssembleBoundaryLoad(plain, nil, ConstantCoefficient{Value: 1})
	if err != nil {
		t.Fatal(err)
	}
	near(t, vectorSum(v), 0, 0, "no boundary")
}
