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

// Package mesh reads MFEM mesh v1.0 and refines triangles and quadrilaterals.
// Signatures are fixed by docs/ARCHITECTURE.md.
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
	if m == nil || len(m.BdrAttr) == 0 {
		return []int{}
	}
	attrs := make([]int, len(m.BdrAttr))
	copy(attrs, m.BdrAttr)
	sort.Ints(attrs)
	n := 1
	for _, a := range attrs[1:] {
		if a != attrs[n-1] {
			attrs[n] = a
			n++
		}
	}
	return attrs[:n:n]
}

// MaxBdrAttribute returns 0 when there is no boundary.
func (m *Mesh) MaxBdrAttribute() int {
	if m == nil || len(m.BdrAttr) == 0 {
		return 0
	}
	max := m.BdrAttr[0]
	for _, a := range m.BdrAttr[1:] {
		if a > max {
			max = a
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
	switch g {
	case Point:
		return 1, true
	case Segment:
		return 2, true
	case Triangle:
		return 3, true
	case Square, Tetrahedron:
		return 4, true
	case Cube:
		return 8, true
	default:
		return 0, false
	}
}
