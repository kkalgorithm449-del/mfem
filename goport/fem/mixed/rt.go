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

// RT0Triangle is the lowest-order Raviart-Thomas element on a triangle.
// It has one normal-flux degree of freedom per edge. The reference basis
// matches RT0TriangleFiniteElement::CalcVShape:
//
//	φ0 = (x, y-1), φ1 = (x, y), φ2 = (x-1, y).
//
// The divergence of every basis function is the constant 2, so every RT0
// function has constant divergence.
type RT0Triangle struct{}

// NewRT0Triangle returns the reference RT0 element.
func NewRT0Triangle() RT0Triangle { return RT0Triangle{} }

// NDof is one flux unknown per edge.
func (RT0Triangle) NDof() int { return 3 }

// FaceNormals returns the three outward normals of the reference triangle.
// They are the positive edge tangents turned 90 degrees clockwise:
// (0,-1) on (0,0)->(1,0), (1,1) on (1,0)->(0,1), and (-1,0) on (0,1)->(0,0).
// Each normal has the same length as its edge.
func (RT0Triangle) FaceNormals() [3][2]float64 { return faceNormals() }

// VShape returns the three reference vector basis functions at (x, y).
func (RT0Triangle) VShape(x, y float64) [3][2]float64 {
	return [3][2]float64{
		{x, y - 1},
		{x, y},
		{x - 1, y},
	}
}

// DivShape returns div φ_i. Each entry is the constant 2 at every (x, y).
func (RT0Triangle) DivShape(x, y float64) [3]float64 {
	return [3]float64{2, 2, 2}
}

// Div returns div(Σ c_i φ_i) on the reference triangle. The value does not
// depend on the point.
func (el RT0Triangle) Div(coef [3]float64) float64 {
	d := el.DivShape(0, 0)
	return coef[0]*d[0] + coef[1]*d[1] + coef[2]*d[2]
}

// Value returns Σ c_i φ_i at a reference point.
func (el RT0Triangle) Value(x, y float64, coef [3]float64) [2]float64 {
	return combine(el.VShape(x, y), coef)
}

// ValueAt evaluates the Piola-mapped field at a physical point.
// The map is û = (1/det J) J û_ref, which preserves normal fluxes.
func (el RT0Triangle) ValueAt(tri Triangle, x, y float64, coef [3]float64) ([2]float64, error) {
	xi, eta, err := tri.Inverse(x, y)
	if err != nil {
		return [2]float64{}, err
	}
	return tri.piolaDiv(el.Value(xi, eta, coef))
}

// PhysicalDiv is the constant divergence of the Piola-mapped function.
// It equals Div(coef) / det(J). The reference triangle has det(J) = 1.
func (el RT0Triangle) PhysicalDiv(tri Triangle, coef [3]float64) (float64, error) {
	det, err := tri.det()
	if err != nil {
		return 0, err
	}
	return el.Div(coef) / det, nil
}

// OutwardFlux integrates u·n over one edge. n is the geometric outward unit
// normal, so the three fluxes of a closed triangle sum to the integral of
// the divergence.
func (el RT0Triangle) OutwardFlux(tri Triangle, coef [3]float64, edge int) (float64, error) {
	if err := tri.check(); err != nil {
		return 0, err
	}
	n, length, err := tri.outwardUnit(edge)
	if err != nil {
		return 0, err
	}
	var sum float64
	for _, qp := range gaussLegendre01 {
		xi, eta, err := edgePoint(edge, qp[0])
		if err != nil {
			return 0, err
		}
		u, err := tri.piolaDiv(el.Value(xi, eta, coef))
		if err != nil {
			return 0, err
		}
		sum += qp[1] * dot(u, n) * length
	}
	return sum, nil
}

// OutwardFluxes returns the integrated outward flux on each edge.
func (el RT0Triangle) OutwardFluxes(tri Triangle, coef [3]float64) ([3]float64, error) {
	var out [3]float64
	for k := 0; k < 3; k++ {
		f, err := el.OutwardFlux(tri, coef, k)
		if err != nil {
			return [3]float64{}, err
		}
		out[k] = f
	}
	return out, nil
}
