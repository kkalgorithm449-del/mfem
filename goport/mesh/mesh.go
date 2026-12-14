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

// Package mesh reads MFEM mesh v1.0, inline meshes, and legacy ASCII VTK
// unstructured grids, and uniformly refines triangles, quadrilaterals,
// tetrahedra, and hexahedra.
//
// Signatures fixed by docs/ARCHITECTURE.md stay in place. Wedge and pyramid
// elements are read; UniformRefinement returns an error that names that
// geometry instead of skipping them.
//
// The C++ sources ncmesh.cpp, nurbs.cpp, pmesh.cpp, and pumi.cpp are not
// ported. Their names are the string constants in unimplemented.go. Nothing
// in this package stubs those features as successful no-ops.
package mesh

import (
	"fmt"
	"sort"
)

// Ready is true once this package implements the contract.
var Ready = true

// Geom matches MFEM Geometry::Type.
type Geom int

const (
	Invalid     Geom = -1
	Point       Geom = 0
	Segment     Geom = 1
	Triangle    Geom = 2
	Square      Geom = 3
	Tetrahedron Geom = 4
	Cube        Geom = 5
	Wedge       Geom = 6 // MFEM Geometry::PRISM
	Pyramid     Geom = 7
)

// Mesh is a conforming serial mesh.
// Vertex coordinates are stored in [3]float64; components past the file's
// coordinate dimension stay 0. spaceDim is that coordinate dimension.
type Mesh struct {
	Dim      int
	Vertices [][3]float64

	ElemGeom  []Geom
	ElemAttr  []int
	ElemVerts [][]int

	BdrGeom  []Geom
	BdrAttr  []int
	BdrVerts [][]int

	spaceDim int
}

func (m *Mesh) Dimension() int {
	if m == nil {
		return 0
	}
	return m.Dim
}

func (m *Mesh) NE() int { return len(m.ElemVerts) }

func (m *Mesh) NV() int { return len(m.Vertices) }

func (m *Mesh) NBE() int { return len(m.BdrVerts) }

// BdrAttributes returns sorted unique boundary attributes, ascending.
func (m *Mesh) BdrAttributes() []int {
	if m == nil {
		return []int{}
	}
	return uniqueSorted(m.BdrAttr)
}

// Attributes returns sorted unique element attributes, ascending.
func (m *Mesh) Attributes() []int {
	if m == nil {
		return []int{}
	}
	return uniqueSorted(m.ElemAttr)
}

// MaxBdrAttribute returns 0 when there is no boundary.
func (m *Mesh) MaxBdrAttribute() int {
	if m == nil {
		return 0
	}
	return maxAttr(m.BdrAttr)
}

// MaxAttribute returns 0 when there are no elements.
func (m *Mesh) MaxAttribute() int {
	if m == nil {
		return 0
	}
	return maxAttr(m.ElemAttr)
}

func uniqueSorted(a []int) []int {
	if len(a) == 0 {
		return []int{}
	}
	attrs := make([]int, len(a))
	copy(attrs, a)
	sort.Ints(attrs)
	n := 1
	for _, v := range attrs[1:] {
		if v != attrs[n-1] {
			attrs[n] = v
			n++
		}
	}
	return attrs[:n:n]
}

func maxAttr(a []int) int {
	if len(a) == 0 {
		return 0
	}
	max := a[0]
	for _, v := range a[1:] {
		if v > max {
			max = v
		}
	}
	return max
}

// MarkExternalBoundaries sets marker[attr-1] = 1 for every boundary attribute.
// marker's length is MaxBdrAttribute. On a serial mesh every boundary element
// is external.
func (m *Mesh) MarkExternalBoundaries(marker []int) {
	n := 0
	if m != nil {
		n = m.MaxBdrAttribute()
	}
	if len(marker) != n {
		panic(fmt.Sprintf("mesh: MarkExternalBoundaries marker length %d, MaxBdrAttribute %d", len(marker), n))
	}
	if m == nil || n <= 0 {
		return
	}
	for _, a := range m.BdrAttr {
		if a >= 1 && a <= n {
			marker[a-1] = 1
		}
	}
}

func vertexCount(g Geom) (int, bool) {
	if g < Point || g > Pyramid {
		return 0, false
	}
	return NumVerts(g), true
}
