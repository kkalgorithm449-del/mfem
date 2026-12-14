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

	"mfem.org/goport/mesh"
)

// order1Basis is the order-1 Lagrange basis from docs/ARCHITECTURE.md.
// Triangle nodes are (0,0), (1,0), (0,1). Square nodes are
// (0,0), (1,0), (1,1), (0,1). dphi rows are (dphi/dxi, dphi/deta).
type order1Basis struct {
	phi  []float64
	dphi [][2]float64
}

func basisAt(geom mesh.Geom, x, y float64) (order1Basis, error) {
	switch geom {
	case mesh.Triangle:
		return order1Basis{
			phi: []float64{1 - x - y, x, y},
			dphi: [][2]float64{
				{-1, -1},
				{1, 0},
				{0, 1},
			},
		}, nil
	case mesh.Square:
		return order1Basis{
			phi: []float64{(1 - x) * (1 - y), x * (1 - y), x * y, (1 - x) * y},
			dphi: [][2]float64{
				{-(1 - y), -(1 - x)},
				{1 - y, -x},
				{y, x},
				{-y, 1 - x},
			},
		}, nil
	default:
		return order1Basis{}, fmt.Errorf("algorithms: geometry %d is not a triangle or a square", int(geom))
	}
}

// centroidRule is the single-point rule used for order-1 triangles, and the
// reference-element center for squares. Triangle reference weight 1/2 is the
// area of the reference triangle. Square reference weight 1 is the area of
// the reference square.
func centroidRule(geom mesh.Geom) (x, y, w float64, err error) {
	switch geom {
	case mesh.Triangle:
		return 1.0 / 3.0, 1.0 / 3.0, 0.5, nil
	case mesh.Square:
		return 0.5, 0.5, 1, nil
	default:
		return 0, 0, 0, fmt.Errorf("algorithms: geometry %d has no centroid rule", int(geom))
	}
}

// jacobian returns J = Dx/Dxi for the isoparametric map and det(J).
// J[a][b] = dx_a / d xi_b, using the first two coordinates of each vertex.
func jacobian(verts [][3]float64, dphi [][2]float64) (J [2][2]float64, det float64) {
	for k := range dphi {
		J[0][0] += dphi[k][0] * verts[k][0]
		J[1][0] += dphi[k][0] * verts[k][1]
		J[0][1] += dphi[k][1] * verts[k][0]
		J[1][1] += dphi[k][1] * verts[k][1]
	}
	det = J[0][0]*J[1][1] - J[0][1]*J[1][0]
	return J, det
}

// physicalGrad returns J^{-T} grad_ref, with the signed determinant.
func physicalGrad(J [2][2]float64, det float64, gref [2]float64) [2]float64 {
	return [2]float64{
		(J[1][1]*gref[0] - J[1][0]*gref[1]) / det,
		(-J[0][1]*gref[0] + J[0][0]*gref[1]) / det,
	}
}
