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

	"mfem.org/goport/fem/discretize"
	"mfem.org/goport/mesh"
)

// DiffusionPA applies the order-1 H1 diffusion operator with coefficient 1
// on a mesh of triangles. Setup stores, at each element quadrature point, the
// physical basis gradients and the scaled weight q * w * det(J). Apply
// gathers the three vertex values, forms grad u, and scatters the action.
// The global sparse matrix is never built.
type DiffusionPA struct {
	n     int
	elems []diffusionPAElem
}

type diffusionPAElem struct {
	dof [3]int
	pts []diffusionPAPoint
}

type diffusionPAPoint struct {
	g [3][2]float64
	q float64
}

// NewDiffusionPA builds the partial-assembly data for order-1 H1 on m.
// Every element must be a triangle. The diffusion coefficient is 1, and the
// quadrature is the order-0 triangle rule used by the diffusion integrator
// (one centroid point, reference weight 1/2).
func NewDiffusionPA(m *mesh.Mesh) (*DiffusionPA, error) {
	if m == nil {
		return nil, fmt.Errorf("algorithms: diffusion partial assembly needs a mesh")
	}
	if len(m.ElemGeom) != m.NE() {
		return nil, fmt.Errorf("algorithms: diffusion partial assembly has %d geometries for %d elements", len(m.ElemGeom), m.NE())
	}
	for e, geom := range m.ElemGeom {
		if geom != mesh.Triangle {
			return nil, fmt.Errorf("algorithms: diffusion partial assembly element %d is not a triangle", e)
		}
	}
	space, err := discretize.NewH1Space(m, 1)
	if err != nil {
		return nil, fmt.Errorf("algorithms: diffusion partial assembly: %w", err)
	}
	fe, err := discretize.NewH1Element(mesh.Triangle, 1)
	if err != nil {
		return nil, fmt.Errorf("algorithms: diffusion partial assembly: %w", err)
	}
	// Order-1 Pk diffusion integrates gradients of degree 0.
	ir, err := discretize.IntegrationRuleFor(mesh.Triangle, 0)
	if err != nil {
		return nil, fmt.Errorf("algorithms: diffusion partial assembly: %w", err)
	}
	if len(ir.Points) == 0 {
		return nil, fmt.Errorf("algorithms: diffusion partial assembly has an empty quadrature rule")
	}

	elems := make([]diffusionPAElem, m.NE())
	for e := 0; e < m.NE(); e++ {
		dofs := space.ElementDofs(e)
		if len(dofs) != 3 {
			return nil, fmt.Errorf("algorithms: diffusion partial assembly element %d has %d dofs, want 3", e, len(dofs))
		}
		var dof [3]int
		nodes := make([][3]float64, 3)
		for i := 0; i < 3; i++ {
			id := dofs[i]
			if id < 0 || id >= m.NV() {
				return nil, fmt.Errorf("algorithms: diffusion partial assembly element %d dof %d is outside the mesh", e, id)
			}
			dof[i] = id
			nodes[i] = m.Vertices[id]
		}
		tr, err := discretize.NewIsoparametric(mesh.Triangle, nodes)
		if err != nil {
			return nil, fmt.Errorf("algorithms: diffusion partial assembly element %d: %w", e, err)
		}
		pts := make([]diffusionPAPoint, len(ir.Points))
		for p, ip := range ir.Points {
			g, det, err := tr.CalcPhysDShape(fe, ip.X, ip.Y, ip.Z)
			if err != nil {
				return nil, fmt.Errorf("algorithms: diffusion partial assembly element %d: %w", e, err)
			}
			if len(g) != 3 {
				return nil, fmt.Errorf("algorithms: diffusion partial assembly element %d has %d gradients", e, len(g))
			}
			var sample diffusionPAPoint
			for i := 0; i < 3; i++ {
				if len(g[i]) < 2 {
					return nil, fmt.Errorf("algorithms: diffusion partial assembly element %d gradient %d has length %d", e, i, len(g[i]))
				}
				sample.g[i][0] = g[i][0]
				sample.g[i][1] = g[i][1]
			}
			// Coefficient 1. det is signed, matching DiffusionIntegrator.
			sample.q = ip.Weight * det
			pts[p] = sample
		}
		elems[e] = diffusionPAElem{dof: dof, pts: pts}
	}
	return &DiffusionPA{n: space.TrueVSize(), elems: elems}, nil
}

// Size is the length of the order-1 H1 vector this operator accepts.
func (op *DiffusionPA) Size() int {
	if op == nil {
		return 0
	}
	return op.n
}

// Apply returns y = A x for the diffusion operator. x is not modified.
func (op *DiffusionPA) Apply(x []float64) ([]float64, error) {
	if op == nil {
		return nil, fmt.Errorf("algorithms: nil diffusion partial assembly")
	}
	if len(x) != op.n {
		return nil, fmt.Errorf("algorithms: diffusion partial assembly vector has length %d, want %d", len(x), op.n)
	}
	y := make([]float64, op.n)
	for _, el := range op.elems {
		var xu [3]float64
		for k := 0; k < 3; k++ {
			xu[k] = x[el.dof[k]]
		}
		for _, pt := range el.pts {
			var gu [2]float64
			for k := 0; k < 3; k++ {
				gu[0] += xu[k] * pt.g[k][0]
				gu[1] += xu[k] * pt.g[k][1]
			}
			for i := 0; i < 3; i++ {
				y[el.dof[i]] += pt.q * (pt.g[i][0]*gu[0] + pt.g[i][1]*gu[1])
			}
		}
	}
	return y, nil
}
