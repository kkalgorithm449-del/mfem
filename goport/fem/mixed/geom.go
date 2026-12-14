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

package mixed

import (
	"fmt"
	"math"

	"mfem.org/goport/mesh"
)

// Two-point Gauss-Legendre rule on [0, 1]. Exact for polynomials through
// degree 3, which covers the constant edge traces of these elements.
var gaussLegendre01 = func() [2][2]float64 {
	h := 0.5 / math.Sqrt(3)
	return [2][2]float64{{0.5 - h, 0.5}, {0.5 + h, 0.5}}
}()

// Positive tangents of the reference edges. Edge k is positive from the
// first vertex of that edge to the second: (0,0)->(1,0), (1,0)->(0,1),
// (0,1)->(0,0). See the package comment.
func positiveTangents() [3][2]float64 {
	return [3][2]float64{{1, 0}, {-1, 1}, {0, -1}}
}

// Outward RT0 normals, the clockwise quarter-turn of positiveTangents.
// Matches RT0TriangleFiniteElement::nk in fem/fe/fe_fixed_order.cpp.
func faceNormals() [3][2]float64 {
	return [3][2]float64{{0, -1}, {1, 1}, {-1, 0}}
}

// Triangle is a straight triangle. Vertex i maps to reference vertex i,
// which is (0,0), (1,0), or (0,1).
type Triangle struct {
	V [3][2]float64
}

// ReferenceTriangle is the element (0,0), (1,0), (0,1).
func ReferenceTriangle() Triangle {
	return Triangle{V: [3][2]float64{{0, 0}, {1, 0}, {0, 1}}}
}

// TriangleOf reads element elem. The element must be a non-degenerate triangle.
func TriangleOf(m *mesh.Mesh, elem int) (Triangle, error) {
	if m == nil {
		return Triangle{}, fmt.Errorf("mixed: mesh is nil")
	}
	if elem < 0 || elem >= len(m.ElemVerts) {
		return Triangle{}, fmt.Errorf("mixed: element %d is outside the mesh", elem)
	}
	if elem >= len(m.ElemGeom) || m.ElemGeom[elem] != mesh.Triangle {
		g := mesh.Invalid
		if elem < len(m.ElemGeom) {
			g = m.ElemGeom[elem]
		}
		return Triangle{}, fmt.Errorf("mixed: element %d has geometry %s; only triangles are supported", elem, g)
	}
	verts := m.ElemVerts[elem]
	if len(verts) != 3 {
		return Triangle{}, fmt.Errorf("mixed: triangle %d has %d vertices", elem, len(verts))
	}
	var t Triangle
	for i, id := range verts {
		if id < 0 || id >= len(m.Vertices) {
			return Triangle{}, fmt.Errorf("mixed: element %d references vertex %d", elem, id)
		}
		t.V[i] = [2]float64{m.Vertices[id][0], m.Vertices[id][1]}
	}
	if err := t.check(); err != nil {
		return Triangle{}, err
	}
	return t, nil
}

// Area is the positive area of the triangle.
func (t Triangle) Area() float64 {
	_, det := t.jacobian()
	if det < 0 {
		return -det * 0.5
	}
	return det * 0.5
}

// Map sends reference coordinates to the triangle.
func (t Triangle) Map(xi, eta float64) [2]float64 {
	l0 := 1 - xi - eta
	return [2]float64{
		l0*t.V[0][0] + xi*t.V[1][0] + eta*t.V[2][0],
		l0*t.V[0][1] + xi*t.V[1][1] + eta*t.V[2][1],
	}
}

// Inverse maps a physical point back to reference coordinates.
func (t Triangle) Inverse(x, y float64) (xi, eta float64, err error) {
	if err = t.check(); err != nil {
		return 0, 0, err
	}
	J, det := t.jacobian()
	dx := x - t.V[0][0]
	dy := y - t.V[0][1]
	xi = (J[1][1]*dx - J[0][1]*dy) / det
	eta = (-J[1][0]*dx + J[0][0]*dy) / det
	return xi, eta, nil
}

func (t Triangle) jacobian() (J [2][2]float64, det float64) {
	// Columns are ∂x/∂ξ and ∂x/∂η for x = v0*(1-ξ-η) + v1*ξ + v2*η.
	J[0][0] = t.V[1][0] - t.V[0][0]
	J[1][0] = t.V[1][1] - t.V[0][1]
	J[0][1] = t.V[2][0] - t.V[0][0]
	J[1][1] = t.V[2][1] - t.V[0][1]
	det = J[0][0]*J[1][1] - J[0][1]*J[1][0]
	return J, det
}

func (t Triangle) check() error {
	_, det := t.jacobian()
	if det == 0 || math.IsNaN(det) || math.IsInf(det, 0) {
		return fmt.Errorf("mixed: triangle is degenerate")
	}
	return nil
}

// piolaDiv is the contravariant Piola map û = (1/det J) J û_ref.
func (t Triangle) piolaDiv(uref [2]float64) ([2]float64, error) {
	if err := t.check(); err != nil {
		return [2]float64{}, err
	}
	J, det := t.jacobian()
	return [2]float64{
		(J[0][0]*uref[0] + J[0][1]*uref[1]) / det,
		(J[1][0]*uref[0] + J[1][1]*uref[1]) / det,
	}, nil
}

// piolaCurl is the covariant Piola map û = J^{-T} û_ref.
func (t Triangle) piolaCurl(uref [2]float64) ([2]float64, error) {
	if err := t.check(); err != nil {
		return [2]float64{}, err
	}
	J, det := t.jacobian()
	return [2]float64{
		(J[1][1]*uref[0] - J[1][0]*uref[1]) / det,
		(-J[0][1]*uref[0] + J[0][0]*uref[1]) / det,
	}, nil
}

func (t Triangle) det() (float64, error) {
	if err := t.check(); err != nil {
		return 0, err
	}
	_, det := t.jacobian()
	return det, nil
}

// edgeVerts returns the local vertices of edge, positive from a to b.
func edgeVerts(edge int) (a, b int, err error) {
	switch edge {
	case 0:
		return 0, 1, nil
	case 1:
		return 1, 2, nil
	case 2:
		return 2, 0, nil
	default:
		return 0, 0, fmt.Errorf("mixed: edge %d is outside 0..2", edge)
	}
}

// edgePoint is the reference point at parameter s in [0, 1], moving in the
// positive direction of the edge.
func edgePoint(edge int, s float64) (xi, eta float64, err error) {
	switch edge {
	case 0:
		return s, 0, nil
	case 1:
		return 1 - s, s, nil
	case 2:
		return 0, 1 - s, nil
	default:
		return 0, 0, fmt.Errorf("mixed: edge %d is outside 0..2", edge)
	}
}

// edgeVector is the physical displacement along the positive edge direction.
func (t Triangle) edgeVector(edge int) (d [2]float64, length float64, err error) {
	a, b, err := edgeVerts(edge)
	if err != nil {
		return [2]float64{}, 0, err
	}
	d = [2]float64{t.V[b][0] - t.V[a][0], t.V[b][1] - t.V[a][1]}
	length = math.Hypot(d[0], d[1])
	if length == 0 || math.IsNaN(length) {
		return d, 0, fmt.Errorf("mixed: edge %d has zero length", edge)
	}
	return d, length, nil
}

// outwardUnit is the geometric outward unit normal of an edge. The normal
// is chosen from the positive edge tangent by a clockwise quarter-turn, then
// flipped when that direction points at the opposite vertex.
func (t Triangle) outwardUnit(edge int) (n [2]float64, length float64, err error) {
	d, length, err := t.edgeVector(edge)
	if err != nil {
		return [2]float64{}, 0, err
	}
	nx, ny := d[1], -d[0]
	ia, ib, err := edgeVerts(edge)
	if err != nil {
		return [2]float64{}, 0, err
	}
	ic := 3 - ia - ib
	vx := t.V[ic][0] - t.V[ia][0]
	vy := t.V[ic][1] - t.V[ia][1]
	if nx*vx+ny*vy > 0 {
		nx, ny = -nx, -ny
	}
	return [2]float64{nx / length, ny / length}, length, nil
}

func dot(a, b [2]float64) float64 {
	return a[0]*b[0] + a[1]*b[1]
}

func combine(shape [3][2]float64, coef [3]float64) [2]float64 {
	var u [2]float64
	for i := range coef {
		u[0] += coef[i] * shape[i][0]
		u[1] += coef[i] * shape[i][1]
	}
	return u
}
