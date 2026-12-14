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

	"mfem.org/goport/general"
	"mfem.org/goport/mesh"
)

// FiniteElementSpace is a scalar continuous H1 space on a conforming mesh.
// Order 1 dofs are vertices. Order 2 dofs are vertices, then one midpoint dof
// per unordered edge, then one interior dof per square. TrueVSize is that count.
type FiniteElementSpace struct {
	mesh     *mesh.Mesh
	order    int
	ndofs    int
	elemDofs [][]int
	trial    map[mesh.Geom]*FiniteElement
	edges    [][2]int
}

// NewH1Space builds an H1 space. Order 1 accepts segments, triangles, squares,
// tetrahedra, and cubes. Order 2 accepts triangles and squares. Every element
// geometry's dimension must equal the mesh dimension.
func NewH1Space(m *mesh.Mesh, order int) (*FiniteElementSpace, error) {
	if m == nil {
		return nil, fmt.Errorf("discretize: mesh is nil")
	}
	if order != 1 && order != 2 {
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
	edgeDofs := 0
	var edges [][2]int
	var edgeOf *general.PairHash
	if order >= 2 {
		edgeDofs = 1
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

	bubbleAt := make([]int, m.NE())
	for i := range bubbleAt {
		bubbleAt[i] = -1
	}
	nbub := 0
	for e, g := range m.ElemGeom {
		nedge := 0
		if edgeDofs > 0 {
			nedge = len(localEdges(g))
		}
		interior := trial[g].ndof - numVerts(g) - nedge*edgeDofs
		if interior < 0 || interior > 1 {
			return nil, fmt.Errorf("discretize: element %d has %d interior dofs", e, interior)
		}
		if interior == 1 {
			bubbleAt[e] = nbub
			nbub++
		}
	}

	ndofs := nv + len(edges) + nbub
	elemDofs := make([][]int, m.NE())
	for e, verts := range m.ElemVerts {
		g := m.ElemGeom[e]
		fe := trial[g]
		dofs := make([]int, 0, fe.ndof)
		dofs = append(dofs, verts...)
		if edgeDofs > 0 {
			for _, loc := range localEdges(g) {
				id, ok := edgeOf.Get(verts[loc[0]], verts[loc[1]])
				if !ok {
					return nil, fmt.Errorf("discretize: element %d is missing an edge", e)
				}
				dofs = append(dofs, nv+id)
			}
		}
		if bubbleAt[e] >= 0 {
			dofs = append(dofs, nv+len(edges)+bubbleAt[e])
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
// basis order: vertices, then edges, then the interior node.
func (s *FiniteElementSpace) ElementDofs(elem int) []int {
	src := s.elemDofs[elem]
	out := make([]int, len(src))
	copy(out, src)
	return out
}

// Edges returns the unordered vertex pairs that own order-2 midpoint dofs,
// smaller index first, in dof order. Order-1 spaces return nil.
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
		case mesh.Triangle, mesh.Square:
			return true
		}
	}
	return false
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

// localEdges matches Geometry::Constants<...>::Edges for triangles and squares.
func localEdges(g mesh.Geom) [][2]int {
	switch g {
	case mesh.Triangle:
		return [][2]int{{0, 1}, {1, 2}, {2, 0}}
	case mesh.Square:
		return [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 0}}
	default:
		return nil
	}
}
