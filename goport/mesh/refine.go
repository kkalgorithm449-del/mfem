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
	"sort"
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

// quadKey is an unordered 4-vertex face. Shared hex faces and boundary
// quads, in any vertex order, map to one face center.
type quadKey struct {
	a, b, c, d int
}

func quadKeyOf(a, b, c, d int) quadKey {
	s := [4]int{a, b, c, d}
	sort.Ints(s[:])
	return quadKey{s[0], s[1], s[2], s[3]}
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
	dim := 0
	for i, g := range m.ElemGeom {
		var d int
		switch g {
		case Triangle, Square:
			d = 2
		case Tetrahedron, Cube:
			d = 3
		case Wedge:
			return fmt.Errorf("element %d has geometry wedge", i)
		case Pyramid:
			return fmt.Errorf("element %d has geometry pyramid", i)
		default:
			return fmt.Errorf("element %d has geometry %s", i, g)
		}
		if dim == 0 {
			dim = d
		} else if dim != d {
			return fmt.Errorf("element %d has dimension %d, mesh has dimension %d", i, d, dim)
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
		if dim == 3 {
			if g != Triangle && g != Square {
				return fmt.Errorf("boundary element %d has geometry %s, want triangle or square", i, g)
			}
		} else if g != Segment {
			return fmt.Errorf("boundary element %d has geometry %s, want segment", i, g)
		}
		want, _ := vertexCount(g)
		if len(m.BdrVerts[i]) != want {
			return fmt.Errorf("boundary element %d: got %d vertices, want %d", i, len(m.BdrVerts[i]), want)
		}
		if err := idsInRange(m.BdrVerts[i], nv); err != nil {
			return fmt.Errorf("boundary element %d: %w", i, err)
		}
	}
	return nil
}

// UniformRefinement splits triangles and squares into 4 children and
// tetrahedra and hexahedra into 8. Edge midpoints are shared by unordered
// endpoint pairs. Each square or hex face also gets one center, and each
// hexahedron gets one body center. Attributes are copied to children.
//
// Triangle (v0, v1, v2), with mAB the midpoint of that edge:
//
//	(v0, m01, m20), (m01, v1, m12), (m20, m12, v2), (m01, m12, m20)
//
// Square child k:
//
//	(vertex k, midpoint of edge k, center, midpoint of the previous edge)
//
// Tetrahedron edges follow fem/geom.hpp: 0 is 0-1, 1 is 0-2, 2 is 0-3,
// 3 is 1-2, 4 is 1-3, 5 is 2-3. The first four children sit at the parent
// vertices. The last four fill the central octahedron and all use the
// diagonal between midpoint(edge 0) and midpoint(edge 5). That is MFEM
// refinement type rt = 0, fixed for every tetrahedron:
//
//	(v0, e0, e1, e2)
//	(e0, v1, e3, e4)
//	(e1, e3, v2, e5)
//	(e2, e4, e5, v3)
//	(e0, e5, e1, e2), (e0, e5, e2, e4), (e0, e5, e4, e3), (e0, e5, e3, e1)
//
// Hexahedron children follow Mesh::UniformRefinement3D. e is the 12 edge
// midpoints, f the 6 face centers, and b the body center, with local edge
// and face numbering from fem/geom.hpp:
//
//	(v0, e0, f0, e3, e8, f1, b, f4)
//	(e0, v1, e1, f0, f1, e9, f2, b)
//	(f0, e1, v2, e2, b, f2, e10, f3)
//	(e3, f0, e2, v3, f4, b, f3, e11)
//	(e8, f1, b, f4, v4, e4, f5, e7)
//	(f1, e9, f2, b, e4, v5, e5, f5)
//	(b, f2, e10, f3, f5, e5, v6, e6)
//	(f4, b, f3, e11, e7, f5, e6, v7)
//
// A wedge or a pyramid returns an error that names the geometry. NURBS
// refinement returns an error. The mesh is left unchanged.
func (m *Mesh) UniformRefinement() error {
	if m == nil {
		return errors.New("mesh: nil mesh")
	}
	if m.nurbs {
		return errors.New("mesh: NURBS refinement is not supported")
	}
	if err := m.validateRefinement(); err != nil {
		return fmt.Errorf("mesh: %w", err)
	}

	verts := make([][3]float64, len(m.Vertices), len(m.Vertices)+8*len(m.ElemVerts))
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
	faces := make(map[quadKey]int)
	faceCenter := func(a, b, c, d int) int {
		k := quadKeyOf(a, b, c, d)
		if id, ok := faces[k]; ok {
			return id
		}
		id := len(verts)
		verts = append(verts, average(m.Vertices, []int{a, b, c, d}))
		faces[k] = id
		return id
	}

	eGeom := make([]Geom, 0, 8*len(m.ElemVerts))
	eAttr := make([]int, 0, 8*len(m.ElemVerts))
	eVerts := make([][]int, 0, 8*len(m.ElemVerts))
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
		case Tetrahedron:
			var e [6]int
			for ei := 0; ei < 6; ei++ {
				e[ei] = midpoint(v[tetEdges[ei][0]], v[tetEdges[ei][1]])
			}
			// Corner tets, then the octahedron along diagonal e0–e5 (rt = 0).
			addElem(Tetrahedron, attr, v[0], e[0], e[1], e[2])
			addElem(Tetrahedron, attr, e[0], v[1], e[3], e[4])
			addElem(Tetrahedron, attr, e[1], e[3], v[2], e[5])
			addElem(Tetrahedron, attr, e[2], e[4], e[5], v[3])
			addElem(Tetrahedron, attr, e[0], e[5], e[1], e[2])
			addElem(Tetrahedron, attr, e[0], e[5], e[2], e[4])
			addElem(Tetrahedron, attr, e[0], e[5], e[4], e[3])
			addElem(Tetrahedron, attr, e[0], e[5], e[3], e[1])
		case Cube:
			var e [12]int
			for ei := 0; ei < 12; ei++ {
				e[ei] = midpoint(v[cubeEdges[ei][0]], v[cubeEdges[ei][1]])
			}
			var f [6]int
			for fi := 0; fi < 6; fi++ {
				fv := cubeFaces[fi]
				f[fi] = faceCenter(v[fv[0]], v[fv[1]], v[fv[2]], v[fv[3]])
			}
			body := len(verts)
			verts = append(verts, average(m.Vertices, v))
			addElem(Cube, attr, v[0], e[0], f[0], e[3], e[8], f[1], body, f[4])
			addElem(Cube, attr, e[0], v[1], e[1], f[0], f[1], e[9], f[2], body)
			addElem(Cube, attr, f[0], e[1], v[2], e[2], body, f[2], e[10], f[3])
			addElem(Cube, attr, e[3], f[0], e[2], v[3], f[4], body, f[3], e[11])
			addElem(Cube, attr, e[8], f[1], body, f[4], v[4], e[4], f[5], e[7])
			addElem(Cube, attr, f[1], e[9], f[2], body, e[4], v[5], e[5], f[5])
			addElem(Cube, attr, body, f[2], e[10], f[3], f[5], e[5], v[6], e[6])
			addElem(Cube, attr, f[4], body, f[3], e[11], e[7], f[5], e[6], v[7])
		}
	}

	bGeom := make([]Geom, 0, 4*len(m.BdrVerts))
	bAttr := make([]int, 0, 4*len(m.BdrVerts))
	bVerts := make([][]int, 0, 4*len(m.BdrVerts))
	addBdr := func(g Geom, attr int, ids ...int) {
		bGeom = append(bGeom, g)
		bAttr = append(bAttr, attr)
		bVerts = append(bVerts, cloneIDs(ids...))
	}
	for i, g := range m.BdrGeom {
		v := m.BdrVerts[i]
		attr := m.BdrAttr[i]
		switch g {
		case Segment:
			mid := midpoint(v[0], v[1])
			addBdr(Segment, attr, v[0], mid)
			addBdr(Segment, attr, mid, v[1])
		case Triangle:
			m01 := midpoint(v[0], v[1])
			m12 := midpoint(v[1], v[2])
			m20 := midpoint(v[2], v[0])
			addBdr(Triangle, attr, v[0], m01, m20)
			addBdr(Triangle, attr, m01, v[1], m12)
			addBdr(Triangle, attr, m20, m12, v[2])
			addBdr(Triangle, attr, m01, m12, m20)
		case Square:
			var edge [4]int
			for k := 0; k < 4; k++ {
				edge[k] = midpoint(v[k], v[(k+1)%4])
			}
			center := faceCenter(v[0], v[1], v[2], v[3])
			for k := 0; k < 4; k++ {
				prev := (k + 3) % 4
				addBdr(Square, attr, v[k], edge[k], center, edge[prev])
			}
		}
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
