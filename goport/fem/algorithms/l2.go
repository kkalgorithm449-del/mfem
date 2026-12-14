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

	"mfem.org/goport/fem"
)

// ElementL2Errors approximates ||u_h - exact||_L2(K) on each element with
// the centroid rule. The global norm is not returned here; L2Error assembles
// it from the same integrals.
//
// On a triangle the point is (1/3, 1/3) and the reference weight is 1/2.
// On a square the point is (1/2, 1/2) and the reference weight is 1.
// The physical weight is the reference weight times |det J|. Order-1 shape
// values come from docs/ARCHITECTURE.md. Kelly and Zienkiewicz-Zhu
// estimators in fem/estimators.cpp are not run.
func ElementL2Errors(g *fem.GridFunction, exact func(x, y float64) float64) ([]float64, error) {
	integrals, err := elementL2Integrals(g, exact)
	if err != nil {
		return nil, err
	}
	local := make([]float64, len(integrals))
	for i, v := range integrals {
		local[i] = math.Sqrt(v)
	}
	return local, nil
}

// L2Error is the centroid-rule L2 norm of u_h - exact over the mesh.
func L2Error(g *fem.GridFunction, exact func(x, y float64) float64) (float64, error) {
	integrals, err := elementL2Integrals(g, exact)
	if err != nil {
		return 0, err
	}
	var sum float64
	for _, v := range integrals {
		sum += v
	}
	return math.Sqrt(sum), nil
}

// L2Norm is L2Error against the zero function.
func L2Norm(g *fem.GridFunction) (float64, error) {
	return L2Error(g, func(float64, float64) float64 { return 0 })
}

func elementL2Integrals(g *fem.GridFunction, exact func(x, y float64) float64) ([]float64, error) {
	if g == nil || g.Space() == nil || g.V == nil {
		return nil, fmt.Errorf("algorithms: nil grid function")
	}
	if exact == nil {
		return nil, fmt.Errorf("algorithms: L2 comparison needs a function")
	}
	m := g.Space().Mesh()
	if m == nil {
		return nil, fmt.Errorf("algorithms: grid function has no mesh")
	}
	if g.V.Size() != g.Space().TrueVSize() {
		return nil, fmt.Errorf("algorithms: grid function has %d values for %d dofs", g.V.Size(), g.Space().TrueVSize())
	}
	out := make([]float64, m.NE())
	for e := 0; e < m.NE(); e++ {
		geom := m.ElemGeom[e]
		ids := m.ElemVerts[e]
		xi, eta, wref, err := centroidRule(geom)
		if err != nil {
			return nil, fmt.Errorf("algorithms: element %d: %w", e, err)
		}
		b, err := basisAt(geom, xi, eta)
		if err != nil {
			return nil, fmt.Errorf("algorithms: element %d: %w", e, err)
		}
		if len(ids) != len(b.phi) {
			return nil, fmt.Errorf("algorithms: element %d has %d vertices", e, len(ids))
		}
		verts := make([][3]float64, len(ids))
		var uh, px, py float64
		for i, id := range ids {
			if id < 0 || id >= g.V.Size() || id >= len(m.Vertices) {
				return nil, fmt.Errorf("algorithms: element %d references vertex %d", e, id)
			}
			verts[i] = m.Vertices[id]
			uh += b.phi[i] * g.V.At(id)
			px += b.phi[i] * verts[i][0]
			py += b.phi[i] * verts[i][1]
		}
		_, det := jacobian(verts, b.dphi)
		if det == 0 || math.IsNaN(det) || math.IsInf(det, 0) {
			return nil, fmt.Errorf("algorithms: element %d has a singular Jacobian", e)
		}
		diff := uh - exact(px, py)
		out[e] = diff * diff * wref * math.Abs(det)
	}
	return out, nil
}
