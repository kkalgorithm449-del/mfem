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

package mesh

import (
	"errors"
	"fmt"
)

// edgeKey is an unordered vertex pair. The same edge from an element and from
// a boundary segment, in either direction, maps to one midpoint.
type edgeKey struct {
	lo, hi int
}

func edgeKeyOf(a, b int) edgeKey {
	if a > b {
		a, b = b, a
	}
	return edgeKey{a, b}
}

func average(verts [][3]float64, ids []int) [3]float64 {
	var s [3]float64
	for _, id := range ids {
		s[0] += verts[id][0]
		s[1] += verts[id][1]
		s[2] += verts[id][2]
	}
	n := float64(len(ids))
	return [3]float64{s[0] / n, s[1] / n, s[2] / n}
}

func cloneIDs(ids ...int) []int {
	out := make([]int, len(ids))
	copy(out, ids)
	return out
}

func idsInRange(ids []int, n int) error {
	for _, id := range ids {
		if id < 0 || id >= n {
			return fmt.Errorf("vertex %d out of range", id)
		}
	}
	return nil
}

func (m *Mesh) validateRefinement() error {
	if len(m.ElemGeom) != len(m.ElemVerts) || len(m.ElemAttr) != len(m.ElemVerts) {
		return errors.New("element arrays have different lengths")
	}
	if len(m.BdrGeom) != len(m.BdrVerts) || len(m.BdrAttr) != len(m.BdrVerts) {
		return errors.New("boundary arrays have different lengths")
	}
	nv := len(m.Vertices)
	for i, g := range m.ElemGeom {
		if g != Triangle && g != Square {
			return fmt.Errorf("element %d has geometry %d, want triangle or square", i, int(g))
		}
		want, _ := vertexCount(g)
		if len(m.ElemVerts[i]) != want {
			return fmt.Errorf("element %d: got %d vertices, want %d", i, len(m.ElemVerts[i]), want)
		}
		if err := idsInRange(m.ElemVerts[i], nv); err != nil {
			return fmt.Errorf("element %d: %w", i, err)
		}
	}
	for i, g := range m.BdrGeom {
		if g != Segment {
			return fmt.Errorf("boundary element %d has geometry %d, want segment", i, int(g))
		}
		if len(m.BdrVerts[i]) != 2 {
			return fmt.Errorf("boundary element %d: got %d vertices, want 2", i, len(m.BdrVerts[i]))
		}
		if err := idsInRange(m.BdrVerts[i], nv); err != nil {
			return fmt.Errorf("boundary element %d: %w", i, err)
		}
	}
	return nil
}

// UniformRefinement splits each triangle into 4 triangles and each square
// into 4 squares. Edge midpoints are shared by unordered endpoint pairs,
// including boundary segments. Each square also gets a center vertex.
// Child connectivity follows the parent vertex order:
//
//	triangle (v0, v1, v2) ->
//	  (v0, m01, m20), (m01, v1, m12), (m20, m12, v2), (m01, m12, m20)
//	square child k ->
//	  (vertex k, midpoint of edge k, center, midpoint of the previous edge)
func (m *Mesh) UniformRefinement() error {
	if m == nil {
		return errors.New("mesh: nil mesh")
	}
	if err := m.validateRefinement(); err != nil {
		return fmt.Errorf("mesh: %w", err)
	}

	verts := make([][3]float64, len(m.Vertices), len(m.Vertices)+4*len(m.ElemVerts)+len(m.ElemVerts)+len(m.BdrVerts))
	copy(verts, m.Vertices)
	mids := make(map[edgeKey]int)
	midpoint := func(a, b int) int {
		k := edgeKeyOf(a, b)
		if id, ok := mids[k]; ok {
			return id
		}
		id := len(verts)
		verts = append(verts, average(m.Vertices, []int{a, b}))
		mids[k] = id
		return id
	}

	nChild := 4 * len(m.ElemVerts)
	eGeom := make([]Geom, 0, nChild)
	eAttr := make([]int, 0, nChild)
	eVerts := make([][]int, 0, nChild)
	addElem := func(g Geom, attr int, ids ...int) {
		eGeom = append(eGeom, g)
		eAttr = append(eAttr, attr)
		eVerts = append(eVerts, cloneIDs(ids...))
	}

	for i, g := range m.ElemGeom {
		v := m.ElemVerts[i]
		attr := m.ElemAttr[i]
		switch g {
		case Triangle:
			m01 := midpoint(v[0], v[1])
			m12 := midpoint(v[1], v[2])
			m20 := midpoint(v[2], v[0])
			addElem(Triangle, attr, v[0], m01, m20)
			addElem(Triangle, attr, m01, v[1], m12)
			addElem(Triangle, attr, m20, m12, v[2])
			addElem(Triangle, attr, m01, m12, m20)
		case Square:
			var edge [4]int
			for k := 0; k < 4; k++ {
				edge[k] = midpoint(v[k], v[(k+1)%4])
			}
			center := len(verts)
			verts = append(verts, average(m.Vertices, v))
			for k := 0; k < 4; k++ {
				prev := (k + 3) % 4
				addElem(Square, attr, v[k], edge[k], center, edge[prev])
			}
		}
	}

	bGeom := make([]Geom, 0, 2*len(m.BdrVerts))
	bAttr := make([]int, 0, 2*len(m.BdrVerts))
	bVerts := make([][]int, 0, 2*len(m.BdrVerts))
	for i, v := range m.BdrVerts {
		mid := midpoint(v[0], v[1])
		attr := m.BdrAttr[i]
		bGeom = append(bGeom, Segment, Segment)
		bAttr = append(bAttr, attr, attr)
		bVerts = append(bVerts, cloneIDs(v[0], mid), cloneIDs(mid, v[1]))
	}

	m.Vertices = verts
	m.ElemGeom = eGeom
	m.ElemAttr = eAttr
	m.ElemVerts = eVerts
	m.BdrGeom = bGeom
	m.BdrAttr = bAttr
	m.BdrVerts = bVerts
	return nil
}
