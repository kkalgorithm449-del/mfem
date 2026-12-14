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
	"fmt"
	"sort"

	"mfem.org/goport/general"
	"mfem.org/goport/mesh"
)

// FiniteElementSpace is a scalar continuous H1 space on a conforming mesh.
// Order 1 dofs are vertices. Order 2 dofs are vertices, then one midpoint dof
// per unordered edge, face midpoints on cubes, then one volume dof per square
// or cube. Order 3 triangle dofs are vertices, two nodes on each edge ordered
// from the lower vertex index toward the higher, then one bubble. TrueVSize
// is that count.
type FiniteElementSpace struct {
	mesh     *mesh.Mesh
	order    int
	ndofs    int
	elemDofs [][]int
	trial    map[mesh.Geom]*FiniteElement
	edges    [][2]int
}

// NewH1Space builds an H1 space. Order 1 accepts segments, triangles, squares,
// tetrahedra, and cubes. Order 2 accepts segments, triangles, squares,
// tetrahedra, and cubes. Order 3 accepts triangles. Every element geometry's
// dimension must equal the mesh dimension.
func NewH1Space(m *mesh.Mesh, order int) (*FiniteElementSpace, error) {
	if m == nil {
		return nil, fmt.Errorf("discretize: mesh is nil")
	}
	if order < 1 {
		return nil, fmt.Errorf("discretize: H1 order %d is not supported", order)
	}
	if len(m.ElemGeom) != len(m.ElemVerts) {
		return nil, fmt.Errorf("discretize: %d element geometries for %d elements", len(m.ElemGeom), len(m.ElemVerts))
	}
	trial := make(map[mesh.Geom]*FiniteElement)
	for i, g := range m.ElemGeom {
		if geomDim(g) != m.Dimension() {
			return nil, fmt.Errorf("discretize: element %d %s does not match mesh dimension %d", i, geomName(g), m.Dimension())
		}
		if !spaceSupports(order, g) {
			return nil, fmt.Errorf("discretize: H1 order %d does not support %s", order, geomName(g))
		}
		if len(m.ElemVerts[i]) != numVerts(g) {
			return nil, fmt.Errorf("discretize: element %d has %d vertices", i, len(m.ElemVerts[i]))
		}
		for _, v := range m.ElemVerts[i] {
			if v < 0 || v >= m.NV() {
				return nil, fmt.Errorf("discretize: element %d references vertex %d", i, v)
			}
		}
		if _, ok := trial[g]; !ok {
			fe, err := NewH1Element(g, order)
			if err != nil {
				return nil, err
			}
			trial[g] = fe
		}
	}

	nv := m.NV()
	edgeNodes := 0
	var edges [][2]int
	var edgeOf *general.PairHash
	if order >= 2 {
		edgeNodes = order - 1
		edgeOf = general.NewPairHash(m.NE() * 4)
		for e, verts := range m.ElemVerts {
			for _, loc := range localEdges(m.ElemGeom[e]) {
				a, b := verts[loc[0]], verts[loc[1]]
				if _, ok := edgeOf.Get(a, b); ok {
					continue
				}
				edgeOf.Set(a, b, len(edges))
				if a > b {
					a, b = b, a
				}
				edges = append(edges, [2]int{a, b})
			}
		}
	}

	faceMult := 0
	faceOf := make(map[int64]int)
	if order >= 2 {
		for e, verts := range m.ElemVerts {
			g := m.ElemGeom[e]
			for _, loc := range localFaces(g) {
				fv := [4]int{verts[loc[0]], verts[loc[1]], verts[loc[2]], verts[loc[3]]}
				key := faceKey(fv)
				if _, ok := faceOf[key]; ok {
					continue
				}
				faceOf[key] = len(faceOf)
			}
		}
		faceMult = len(faceOf)
		if faceMult > 0 {
			faceMult = 1
		}
	}

	volAt := make([]int, m.NE())
	for i := range volAt {
		volAt[i] = -1
	}
	nbVol := 0
	for e, g := range m.ElemGeom {
		fe := trial[g]
		nedge := len(localEdges(g)) * edgeNodes
		nface := len(localFaces(g)) * faceMult
		nvol := fe.ndof - numVerts(g) - nedge - nface
		if nvol < 0 || nvol > 1 {
			return nil, fmt.Errorf("discretize: element %d has %d volume dofs", e, nvol)
		}
		if nvol == 1 {
			volAt[e] = nbVol
			nbVol++
		}
	}

	ndofs := nv + len(edges)*edgeNodes + len(faceOf) + nbVol
	elemDofs := make([][]int, m.NE())
	for e, verts := range m.ElemVerts {
		g := m.ElemGeom[e]
		fe := trial[g]
		dofs := make([]int, 0, fe.ndof)
		dofs = append(dofs, verts...)
		if edgeNodes > 0 {
			for _, loc := range localEdges(g) {
				a, b := verts[loc[0]], verts[loc[1]]
				id, ok := edgeOf.Get(a, b)
				if !ok {
					return nil, fmt.Errorf("discretize: element %d is missing an edge", e)
				}
				// Global edge nodes run from the lower vertex index toward the
				// higher one. Reverse them when the local edge runs the other way.
				dofs = appendEdgeNodes(dofs, nv+id*edgeNodes, edgeNodes, a <= b)
			}
		}
		if faceMult > 0 {
			base := nv + len(edges)*edgeNodes
			for _, loc := range localFaces(g) {
				fv := [4]int{verts[loc[0]], verts[loc[1]], verts[loc[2]], verts[loc[3]]}
				id, ok := faceOf[faceKey(fv)]
				if !ok {
					return nil, fmt.Errorf("discretize: element %d is missing a face", e)
				}
				dofs = append(dofs, base+id)
			}
		}
		if volAt[e] >= 0 {
			dofs = append(dofs, nv+len(edges)*edgeNodes+len(faceOf)+volAt[e])
		}
		if len(dofs) != fe.ndof {
			return nil, fmt.Errorf("discretize: element %d has %d dofs, basis has %d", e, len(dofs), fe.ndof)
		}
		elemDofs[e] = dofs
	}

	return &FiniteElementSpace{
		mesh:     m,
		order:    order,
		ndofs:    ndofs,
		elemDofs: elemDofs,
		trial:    trial,
		edges:    edges,
	}, nil
}

func (s *FiniteElementSpace) Mesh() *mesh.Mesh { return s.mesh }

func (s *FiniteElementSpace) Order() int { return s.order }

// TrueVSize is the number of scalar degrees of freedom.
func (s *FiniteElementSpace) TrueVSize() int { return s.ndofs }

// ElementDofs returns a copy of the scalar dof indices for element elem, in
// basis order: vertices, then edges, then face midpoints on cubes, then the
// volume node.
func (s *FiniteElementSpace) ElementDofs(elem int) []int {
	src := s.elemDofs[elem]
	out := make([]int, len(src))
	copy(out, src)
	return out
}

// Edges returns the unordered vertex pairs that own edge nodes, smaller index
// first, in dof order. Each pair owns one midpoint at order 2 and two nodes
// at order 3. Order-1 spaces return nil.
func (s *FiniteElementSpace) Edges() [][2]int {
	if len(s.edges) == 0 {
		return nil
	}
	out := make([][2]int, len(s.edges))
	copy(out, s.edges)
	return out
}

func (s *FiniteElementSpace) elementFE(elem int) *FiniteElement {
	return s.trial[s.mesh.ElemGeom[elem]]
}

func (s *FiniteElementSpace) elementMap(elem int) (*IsoparametricTransformation, error) {
	ids := s.mesh.ElemVerts[elem]
	nodes := make([][3]float64, len(ids))
	for i, id := range ids {
		nodes[i] = s.mesh.Vertices[id]
	}
	return NewIsoparametric(s.mesh.ElemGeom[elem], nodes)
}

func spaceSupports(order int, g mesh.Geom) bool {
	switch order {
	case 1:
		switch g {
		case mesh.Segment, mesh.Triangle, mesh.Square, mesh.Tetrahedron, mesh.Cube:
			return true
		}
	case 2:
		switch g {
		case mesh.Segment, mesh.Triangle, mesh.Square, mesh.Tetrahedron, mesh.Cube:
			return true
		}
	case 3:
		return g == mesh.Triangle
	}
	return false
}

// appendEdgeNodes adds n dofs that start at base. forward lists them from the
// lower vertex index toward the higher one.
func appendEdgeNodes(dofs []int, base, n int, forward bool) []int {
	if forward {
		for k := 0; k < n; k++ {
			dofs = append(dofs, base+k)
		}
		return dofs
	}
	for k := n - 1; k >= 0; k-- {
		dofs = append(dofs, base+k)
	}
	return dofs
}

func numVerts(g mesh.Geom) int {
	switch g {
	case mesh.Segment:
		return 2
	case mesh.Triangle:
		return 3
	case mesh.Square, mesh.Tetrahedron:
		return 4
	case mesh.Cube:
		return 8
	default:
		return 0
	}
}

// localEdges matches Geometry::Constants<...>::Edges.
func localEdges(g mesh.Geom) [][2]int {
	switch g {
	case mesh.Segment:
		return [][2]int{{0, 1}}
	case mesh.Triangle:
		return [][2]int{{0, 1}, {1, 2}, {2, 0}}
	case mesh.Square:
		return [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 0}}
	case mesh.Tetrahedron:
		return [][2]int{{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}
	case mesh.Cube:
		return [][2]int{
			{0, 1}, {1, 2}, {3, 2}, {0, 3}, {4, 5}, {5, 6},
			{7, 6}, {4, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
		}
	default:
		return nil
	}
}

// localFaces matches Geometry::Constants<Geometry::CUBE>::Faces.
func localFaces(g mesh.Geom) [][4]int {
	if g != mesh.Cube {
		return nil
	}
	return [][4]int{
		{3, 2, 1, 0}, {0, 1, 5, 4}, {1, 2, 6, 5},
		{2, 3, 7, 6}, {3, 0, 4, 7}, {4, 5, 6, 7},
	}
}

func faceKey(verts [4]int) int64 {
	v := []int{verts[0], verts[1], verts[2], verts[3]}
	sort.Ints(v)
	return int64(v[0]) | int64(v[1])<<16 | int64(v[2])<<32 | int64(v[3])<<48
}
