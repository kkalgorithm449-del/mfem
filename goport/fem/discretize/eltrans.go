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
	"math"

	"mfem.org/goport/mesh"
)

// IsoparametricTransformation is the order-1 geometry map
// x(ξ) = Σ φ_i(ξ) node_i. The Jacobian uses the first Dim coordinates.
// Higher-order curved nodes are not applied by the space assembler.
type IsoparametricTransformation struct {
	fe    *FiniteElement
	nodes [][3]float64
}

// NewIsoparametric builds a straight-sided map. nodes has one entry per
// vertex of geom, in reference-node order.
func NewIsoparametric(geom mesh.Geom, nodes [][3]float64) (*IsoparametricTransformation, error) {
	fe, err := NewH1Element(geom, 1)
	if err != nil {
		return nil, err
	}
	if len(nodes) != fe.ndof {
		return nil, fmt.Errorf("discretize: %s map has %d nodes, geometry order 1 needs %d", geomName(geom), len(nodes), fe.ndof)
	}
	cp := make([][3]float64, len(nodes))
	copy(cp, nodes)
	return &IsoparametricTransformation{fe: fe, nodes: cp}, nil
}

// OrderW matches IsoparametricTransformation::OrderW for the geometry element.
func (t *IsoparametricTransformation) OrderW() int {
	p := t.fe.order
	d := t.fe.dim
	if t.fe.tensor {
		return p*d - 1
	}
	return (p - 1) * d
}

func (t *IsoparametricTransformation) Dim() int { return t.fe.dim }

// Transform evaluates the geometry map. Components beyond Dim stay 0 when the
// nodes have zeros there; stored coordinates are all interpolated.
func (t *IsoparametricTransformation) Transform(x, y, z float64) [3]float64 {
	phi := make([]float64, t.fe.ndof)
	t.fe.evalShape(x, y, z, phi)
	var p [3]float64
	for k, s := range phi {
		p[0] += s * t.nodes[k][0]
		p[1] += s * t.nodes[k][1]
		p[2] += s * t.nodes[k][2]
	}
	return p
}

// Jacobian returns J[a][b] = ∂x_a/∂ξ_b and det(J). The determinant is signed.
func (t *IsoparametricTransformation) Jacobian(x, y, z float64) (J [][]float64, det float64) {
	raw, det := t.jacobian(x, y, z)
	dim := t.fe.dim
	J = make([][]float64, dim)
	for a := 0; a < dim; a++ {
		row := make([]float64, dim)
		copy(row, raw[a*dim:(a+1)*dim])
		J[a] = row
	}
	return J, det
}

// Weight returns det(J), including a negative sign for reversed orientation.
func (t *IsoparametricTransformation) Weight(x, y, z float64) float64 {
	_, det := t.jacobian(x, y, z)
	return det
}

// CalcPhysDShape returns J^{-T} grad_ref for fe. g[i][a] is ∂φ_i/∂x_a.
// fe.Dim must equal the map dimension. det is det(J).
func (t *IsoparametricTransformation) CalcPhysDShape(fe *FiniteElement, x, y, z float64) (g [][]float64, det float64, err error) {
	if fe == nil {
		return nil, 0, fmt.Errorf("discretize: finite element is nil")
	}
	if fe.dim != t.fe.dim {
		return nil, 0, fmt.Errorf("discretize: element dimension %d does not match map dimension %d", fe.dim, t.fe.dim)
	}
	raw, det := t.jacobian(x, y, z)
	if !detOK(det) {
		return nil, det, fmt.Errorf("discretize: singular Jacobian")
	}
	inv := invert(raw, det, fe.dim)
	dref := make([]float64, fe.ndof*fe.dim)
	fe.evalDShape(x, y, z, dref)
	dim := fe.dim
	g = make([][]float64, fe.ndof)
	for i := 0; i < fe.ndof; i++ {
		gi := make([]float64, dim)
		for a := 0; a < dim; a++ {
			s := 0.0
			for b := 0; b < dim; b++ {
				s += inv[b*dim+a] * dref[i*dim+b]
			}
			gi[a] = s
		}
		g[i] = gi
	}
	return g, det, nil
}

func (t *IsoparametricTransformation) jacobian(x, y, z float64) (J []float64, det float64) {
	dim := t.fe.dim
	nd := t.fe.ndof
	dshape := make([]float64, nd*dim)
	t.fe.evalDShape(x, y, z, dshape)
	J = make([]float64, dim*dim)
	for k := 0; k < nd; k++ {
		for a := 0; a < dim; a++ {
			va := t.nodes[k][a]
			if va == 0 {
				continue
			}
			for b := 0; b < dim; b++ {
				J[a*dim+b] += va * dshape[k*dim+b]
			}
		}
	}
	return J, determinant(J, dim)
}

func detOK(det float64) bool {
	return det != 0 && !math.IsNaN(det) && !math.IsInf(det, 0)
}

func determinant(J []float64, dim int) float64 {
	switch dim {
	case 1:
		return J[0]
	case 2:
		return J[0]*J[3] - J[1]*J[2]
	case 3:
		return J[0]*(J[4]*J[8]-J[5]*J[7]) -
			J[1]*(J[3]*J[8]-J[5]*J[6]) +
			J[2]*(J[3]*J[7]-J[4]*J[6])
	default:
		return 0
	}
}

// invert returns J^{-1} in row-major order. det must be nonzero.
func invert(J []float64, det float64, dim int) []float64 {
	inv := make([]float64, dim*dim)
	switch dim {
	case 1:
		inv[0] = 1 / det
	case 2:
		inv[0] = J[3] / det
		inv[1] = -J[1] / det
		inv[2] = -J[2] / det
		inv[3] = J[0] / det
	case 3:
		// inv = adjugate / det, adjugate is the transpose of the cofactor matrix.
		c00 := J[4]*J[8] - J[5]*J[7]
		c01 := -(J[3]*J[8] - J[5]*J[6])
		c02 := J[3]*J[7] - J[4]*J[6]
		c10 := -(J[1]*J[8] - J[2]*J[7])
		c11 := J[0]*J[8] - J[2]*J[6]
		c12 := -(J[0]*J[7] - J[1]*J[6])
		c20 := J[1]*J[5] - J[2]*J[4]
		c21 := -(J[0]*J[5] - J[2]*J[3])
		c22 := J[0]*J[4] - J[1]*J[3]
		inv[0] = c00 / det
		inv[1] = c10 / det
		inv[2] = c20 / det
		inv[3] = c01 / det
		inv[4] = c11 / det
		inv[5] = c21 / det
		inv[6] = c02 / det
		inv[7] = c12 / det
		inv[8] = c22 / det
	}
	return inv
}
