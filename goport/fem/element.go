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

package fem

import (
	"fmt"
	"math"

	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

// refBasis holds order-1 Lagrange values and reference gradients at one point.
// Triangle nodes are (0,0), (1,0), (0,1). Square nodes are
// (0,0), (1,0), (1,1), (0,1). Gradients are rows (dphi/dxi, dphi/deta).
type refBasis struct {
	n    int
	phi  [4]float64
	dphi [4][2]float64
}

func referenceBasis(geom mesh.Geom, x, y float64) refBasis {
	switch geom {
	case mesh.Triangle:
		return refBasis{
			n:   3,
			phi: [4]float64{1 - x - y, x, y, 0},
			dphi: [4][2]float64{
				{-1, -1},
				{1, 0},
				{0, 1},
				{0, 0},
			},
		}
	case mesh.Square:
		return refBasis{
			n: 4,
			phi: [4]float64{
				(1 - x) * (1 - y),
				x * (1 - y),
				x * y,
				(1 - x) * y,
			},
			dphi: [4][2]float64{
				{-(1 - y), -(1 - x)},
				{1 - y, -x},
				{y, x},
				{-y, 1 - x},
			},
		}
	default:
		panic(fmt.Sprintf("fem: geometry %d is not a triangle or square", geom))
	}
}

// quadPoint is a reference-element quadrature point. w is the reference weight.
type quadPoint struct {
	x, y, w float64
}

func integrationRule(geom mesh.Geom) []quadPoint {
	switch geom {
	case mesh.Triangle:
		// Centroid rule. The reference triangle has area 1/2.
		return []quadPoint{{x: 1.0 / 3.0, y: 1.0 / 3.0, w: 0.5}}
	case mesh.Square:
		// Tensor 2-point Gauss-Legendre on [0,1].
		// 1D nodes are 1/2 ± 1/(2*sqrt(3)), 1D weights are 1/2.
		h := 1.0 / (2 * math.Sqrt(3))
		n0 := 0.5 - h
		n1 := 0.5 + h
		w := 0.5 * 0.5
		return []quadPoint{
			{x: n0, y: n0, w: w},
			{x: n1, y: n0, w: w},
			{x: n0, y: n1, w: w},
			{x: n1, y: n1, w: w},
		}
	default:
		panic(fmt.Sprintf("fem: geometry %d is not a triangle or square", geom))
	}
}

// jacobian returns J = Dx/Dxi for x(xi) = sum phi_k(xi) * vertex_k, using the
// first dim components of each vertex, and det(J).
//
//	J[a][b] = dx_a / d xi_b
func jacobian(verts [][3]float64, dim int, dphi [4][2]float64, n int) (J [2][2]float64, det float64) {
	for k := 0; k < n; k++ {
		for a := 0; a < dim; a++ {
			J[a][0] += dphi[k][0] * verts[k][a]
			J[a][1] += dphi[k][1] * verts[k][a]
		}
	}
	det = J[0][0]*J[1][1] - J[0][1]*J[1][0]
	return J, det
}

// physicalGrad returns J^{-T} * gref.
func physicalGrad(J [2][2]float64, det float64, gref [2]float64) [2]float64 {
	return [2]float64{
		(J[1][1]*gref[0] - J[1][0]*gref[1]) / det,
		(-J[0][1]*gref[0] + J[0][0]*gref[1]) / det,
	}
}

func elementVertices(m *mesh.Mesh, ids []int) [][3]float64 {
	verts := make([][3]float64, len(ids))
	for i, id := range ids {
		verts[i] = m.Vertices[id]
	}
	return verts
}

func requireDet(det float64, elem int) {
	if det == 0 || math.IsNaN(det) {
		panic(fmt.Sprintf("fem: element %d has a singular Jacobian", elem))
	}
}

// elementDiffusion integrates coef * grad(phi_i) · grad(phi_j).
// The sum is over quadrature of coef * quadWeight * det(J) * dot(g_i, g_j),
// with g = J^{-T} grad_ref.
func elementDiffusion(dim int, geom mesh.Geom, verts [][3]float64, coef float64, elem int) *linalg.DenseMatrix {
	basis0 := referenceBasis(geom, 0, 0)
	el := linalg.NewDenseMatrix(basis0.n, basis0.n)
	for _, qp := range integrationRule(geom) {
		b := referenceBasis(geom, qp.x, qp.y)
		J, det := jacobian(verts, dim, b.dphi, b.n)
		requireDet(det, elem)
		var g [4][2]float64
		for i := 0; i < b.n; i++ {
			g[i] = physicalGrad(J, det, b.dphi[i])
		}
		wt := coef * qp.w * det
		for i := 0; i < b.n; i++ {
			for j := 0; j < b.n; j++ {
				dot := g[i][0]*g[j][0] + g[i][1]*g[j][1]
				el.Add(i, j, wt*dot)
			}
		}
	}
	return el
}

// elementLoad integrates coef * phi_i. Each entry is the sum over quadrature
// of coef * quadWeight * det(J) * phi_i.
func elementLoad(dim int, geom mesh.Geom, verts [][3]float64, coef float64, elem int) []float64 {
	n := referenceBasis(geom, 0, 0).n
	out := make([]float64, n)
	for _, qp := range integrationRule(geom) {
		b := referenceBasis(geom, qp.x, qp.y)
		_, det := jacobian(verts, dim, b.dphi, b.n)
		requireDet(det, elem)
		wt := coef * qp.w * det
		for i := 0; i < b.n; i++ {
			out[i] += wt * b.phi[i]
		}
	}
	return out
}
