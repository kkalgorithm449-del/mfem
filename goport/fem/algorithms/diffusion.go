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

package algorithms

import (
	"fmt"
	"math"

	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

// TriangleDiffusionMatrix assembles the order-1 diffusion element matrix
// coef * (grad phi_i, grad phi_j) with the centroid rule. The integration
// weight is coef * (1/2) * det(J), and physical gradients are J^{-T} grad_ref,
// as in docs/ARCHITECTURE.md.
func TriangleDiffusionMatrix(verts [][3]float64, coef float64) (*linalg.DenseMatrix, error) {
	g, wt, err := triangleDiffusionGeom(verts, coef)
	if err != nil {
		return nil, err
	}
	el := linalg.NewDenseMatrix(3, 3)
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			el.Set(i, j, wt*(g[i][0]*g[j][0]+g[i][1]*g[j][1]))
		}
	}
	return el, nil
}

// ApplyTriangleDiffusion is the matrix-free product of that element operator.
// At the single centroid point it forms grad u from the nodal values, scales
// by the diffusion coefficient and the quadrature weight, and scatters with
// the basis gradients. For a constant vector the product is the row sums of
// TriangleDiffusionMatrix, because the basis is a partition of unity.
//
// This is the CPU action for one order-1 triangle. It does not call libCEED
// and it does not run the tensor PADiffusionApply2D kernel.
func ApplyTriangleDiffusion(verts [][3]float64, coef float64, x []float64) ([]float64, error) {
	if len(x) != 3 {
		return nil, fmt.Errorf("algorithms: triangle diffusion vector has length %d, want 3", len(x))
	}
	g, wt, err := triangleDiffusionGeom(verts, coef)
	if err != nil {
		return nil, err
	}
	var gu [2]float64
	for k := 0; k < 3; k++ {
		gu[0] += x[k] * g[k][0]
		gu[1] += x[k] * g[k][1]
	}
	y := make([]float64, 3)
	for i := 0; i < 3; i++ {
		y[i] = wt * (g[i][0]*gu[0] + g[i][1]*gu[1])
	}
	return y, nil
}

// triangleDiffusionGeom returns physical gradients of the three basis
// functions and the scalar weight coef * w_ref * det(J).
func triangleDiffusionGeom(verts [][3]float64, coef float64) (g [3][2]float64, wt float64, err error) {
	if len(verts) != 3 {
		return g, 0, fmt.Errorf("algorithms: triangle diffusion wants 3 vertices, got %d", len(verts))
	}
	b, err := basisAt(mesh.Triangle, 1.0/3.0, 1.0/3.0)
	if err != nil {
		return g, 0, err
	}
	J, det := jacobian(verts, b.dphi)
	if det == 0 || math.IsNaN(det) || math.IsInf(det, 0) {
		return g, 0, fmt.Errorf("algorithms: triangle diffusion has a singular Jacobian")
	}
	for i := 0; i < 3; i++ {
		g[i] = physicalGrad(J, det, b.dphi[i])
	}
	// Reference triangle area is 1/2, so the centroid weight is 1/2.
	wt = coef * 0.5 * det
	return g, wt, nil
}
