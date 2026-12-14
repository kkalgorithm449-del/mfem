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

import "fmt"

// NDTriangle is the Nedelec edge element of order 1 on a triangle.
// It has one tangential degree of freedom per edge. The reference basis is
// the Whitney form used by ND_TriangleElement at order 1:
//
//	φ0 = (1-y, x), φ1 = (-y, x), φ2 = (-y, x-1).
//
// The curl of every basis function is the constant 2. Positive edge
// direction is the reference-edge orientation in the package comment:
// φ_k · t_k = 1 along edge k, with t_k the positive edge vector.
type NDTriangle struct{}

// NewNDTriangle returns the order-1 Nedelec element on the reference triangle.
func NewNDTriangle() NDTriangle { return NDTriangle{} }

// NDof is one tangential unknown per edge.
func (NDTriangle) NDof() int { return 3 }

// Tangents returns the positive direction of each reference edge.
// Positive means from the first vertex of the edge to the second, in the
// order (0,1), (1,2), (2,0):
//
//	edge 0: (0,0) -> (1,0), tangent (1, 0)
//	edge 1: (1,0) -> (0,1), tangent (-1, 1)
//	edge 2: (0,1) -> (0,0), tangent (0, -1)
//
// These are the edge displacement vectors. The tangential degree of freedom
// is ∫ v·τ ds along that direction. When the tangential component is
// constant, the integral equals the dot product with this tangent.
func (NDTriangle) Tangents() [3][2]float64 { return positiveTangents() }

// VShape returns the three reference vector basis functions at (x, y).
func (NDTriangle) VShape(x, y float64) [3][2]float64 {
	return [3][2]float64{
		{1 - y, x},
		{-y, x},
		{-y, x - 1},
	}
}

// CurlShape returns curl φ_i, with curl(u) = ∂u_y/∂x - ∂u_x/∂y.
// Each entry is the constant 2 at every (x, y).
func (NDTriangle) CurlShape(x, y float64) [3]float64 {
	return [3]float64{2, 2, 2}
}

// Curl returns curl(Σ c_i φ_i) on the reference triangle. The value does not
// depend on the point.
func (el NDTriangle) Curl(coef [3]float64) float64 {
	c := el.CurlShape(0, 0)
	return coef[0]*c[0] + coef[1]*c[1] + coef[2]*c[2]
}

// Value returns Σ c_i φ_i at a reference point.
func (el NDTriangle) Value(x, y float64, coef [3]float64) [2]float64 {
	return combine(el.VShape(x, y), coef)
}

// ValueAt evaluates the covariant Piola image û = J^{-T} û_ref at a physical
// point. Tangential integrals are unchanged by this map.
func (el NDTriangle) ValueAt(tri Triangle, x, y float64, coef [3]float64) ([2]float64, error) {
	xi, eta, err := tri.Inverse(x, y)
	if err != nil {
		return [2]float64{}, err
	}
	return tri.piolaCurl(el.Value(xi, eta, coef))
}

// PhysicalCurl is the constant curl of the Piola-mapped function.
// It equals Curl(coef) / det(J).
func (el NDTriangle) PhysicalCurl(tri Triangle, coef [3]float64) (float64, error) {
	det, err := tri.det()
	if err != nil {
		return 0, err
	}
	return el.Curl(coef) / det, nil
}

// TangentialDOF integrates v·τ ds on one edge of tri. τ is the unit tangent
// in the positive reference direction, and ds is physical arc length.
// v is evaluated in physical coordinates. On the reference triangle a field
// with v · t_k = 1, t_k the positive edge vector, has degree of freedom 1.
func (NDTriangle) TangentialDOF(tri Triangle, edge int, v func(x, y float64) [2]float64) (float64, error) {
	if v == nil {
		return 0, fmt.Errorf("mixed: vector field is nil")
	}
	if err := tri.check(); err != nil {
		return 0, err
	}
	d, _, err := tri.edgeVector(edge)
	if err != nil {
		return 0, err
	}
	ia, ib, err := edgeVerts(edge)
	if err != nil {
		return 0, err
	}
	a := tri.V[ia]
	b := tri.V[ib]
	var sum float64
	for _, qp := range gaussLegendre01 {
		s := qp[0]
		x := a[0] + s*(b[0]-a[0])
		y := a[1] + s*(b[1]-a[1])
		sum += qp[1] * dot(v(x, y), d)
	}
	return sum, nil
}

// Project returns the three tangential degrees of freedom of v.
func (el NDTriangle) Project(tri Triangle, v func(x, y float64) [2]float64) ([3]float64, error) {
	var c [3]float64
	for k := 0; k < 3; k++ {
		dof, err := el.TangentialDOF(tri, k, v)
		if err != nil {
			return [3]float64{}, err
		}
		c[k] = dof
	}
	return c, nil
}
