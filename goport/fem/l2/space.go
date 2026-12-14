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

package l2

import (
	"fmt"

	"mfem.org/goport/mesh"
)

// Space is a scalar discontinuous Lagrange space on triangles.
// Order 0 has one dof per element and shape 1.
// Order 1 has three dofs per element and the reference shapes (1-x-y, x, y).
// Dofs on a shared edge are not identified across elements.
type Space struct {
	mesh  *mesh.Mesh
	order int
	ndof  int
}

// NewSpace builds an order-0 or order-1 L2 space. Every element must be a
// triangle. Order 0 has TrueVSize NE. Order 1 has TrueVSize 3*NE.
func NewSpace(m *mesh.Mesh, order int) (*Space, error) {
	if m == nil {
		return nil, fmt.Errorf("l2: mesh is nil")
	}
	if order != 0 && order != 1 {
		return nil, fmt.Errorf("l2: order %d is not supported", order)
	}
	if len(m.ElemGeom) != len(m.ElemVerts) {
		return nil, fmt.Errorf("l2: %d element geometries for %d elements", len(m.ElemGeom), len(m.ElemVerts))
	}
	for i, g := range m.ElemGeom {
		if g != mesh.Triangle {
			return nil, fmt.Errorf("l2: element %d has geometry %s; only triangles are supported", i, g)
		}
		if len(m.ElemVerts[i]) != 3 {
			return nil, fmt.Errorf("l2: triangle %d has %d vertices", i, len(m.ElemVerts[i]))
		}
		for _, v := range m.ElemVerts[i] {
			if v < 0 || v >= m.NV() {
				return nil, fmt.Errorf("l2: element %d references vertex %d", i, v)
			}
		}
	}
	nd := 1
	if order == 1 {
		nd = 3
	}
	return &Space{mesh: m, order: order, ndof: nd}, nil
}

func (s *Space) Mesh() *mesh.Mesh { return s.mesh }

func (s *Space) Order() int { return s.order }

// TrueVSize is NE for order 0 and 3*NE for order 1.
func (s *Space) TrueVSize() int {
	if s == nil || s.mesh == nil {
		return 0
	}
	return s.mesh.NE() * s.ndof
}

// ElementDofs returns the global dofs of one element, in local basis order.
// Element e owns dofs [e*ndof, e*ndof+ndof).
func (s *Space) ElementDofs(elem int) []int {
	if s == nil || s.mesh == nil || elem < 0 || elem >= s.mesh.NE() {
		panic(fmt.Sprintf("l2: element %d is outside the space", elem))
	}
	out := make([]int, s.ndof)
	base := elem * s.ndof
	for i := range out {
		out[i] = base + i
	}
	return out
}

// Shape returns reference basis values at (x, y).
// Order 0 is the constant 1. Order 1 is (1-x-y, x, y), the same reference
// shapes as the H1 triangle, with dofs that stay local to each element.
func (s *Space) Shape(x, y float64) []float64 {
	if s == nil || s.order == 0 {
		return []float64{1}
	}
	return []float64{1 - x - y, x, y}
}
