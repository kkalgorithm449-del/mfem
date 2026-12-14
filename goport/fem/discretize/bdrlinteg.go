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

	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

// BoundaryLFIntegrator assembles ∫ q φ_i dS on one straight boundary element.
// φ is the trace of the order-1 H1 basis: the segment basis in 2D and the
// triangle basis in 3D. q is required. The quadrature order is order + 1,
// matching BoundaryLFIntegrator's default a = 1, b = 1.
type BoundaryLFIntegrator struct {
	Q Coefficient
}

func NewBoundaryLFIntegrator(q Coefficient) *BoundaryLFIntegrator {
	return &BoundaryLFIntegrator{Q: q}
}

// AssembleBoundaryElement integrates q φ_i over a boundary segment or triangle.
// nodes are the physical vertices in boundary-element order. dS is the
// codimension-1 Jacobian weight, ||dx/dξ|| on a segment and ||∂x/∂ξ × ∂x/∂η||
// on a triangle, times the reference quadrature weight.
func (b *BoundaryLFIntegrator) AssembleBoundaryElement(geom mesh.Geom, nodes [][3]float64) ([]float64, error) {
	if b == nil || b.Q == nil {
		return nil, fmt.Errorf("discretize: boundary linear form coefficient is nil")
	}
	if geom != mesh.Segment && geom != mesh.Triangle {
		return nil, fmt.Errorf("discretize: boundary linear form does not support %s", geomName(geom))
	}
	fe, err := NewH1Element(geom, 1)
	if err != nil {
		return nil, err
	}
	if len(nodes) != fe.ndof {
		return nil, fmt.Errorf("discretize: boundary %s has %d vertices, order-1 basis has %d", geomName(geom), len(nodes), fe.ndof)
	}
	T, err := NewIsoparametric(geom, nodes)
	if err != nil {
		return nil, err
	}
	ir, err := IntegrationRuleFor(geom, fe.order+1)
	if err != nil {
		return nil, err
	}
	out := make([]float64, fe.ndof)
	for _, ip := range ir.Points {
		phi := make([]float64, fe.ndof)
		fe.evalShape(ip.X, ip.Y, ip.Z, phi)
		dS, err := boundarySurfaceWeight(fe, nodes, ip.X, ip.Y, ip.Z)
		if err != nil {
			return nil, err
		}
		phys := T.Transform(ip.X, ip.Y, ip.Z)
		w := ip.Weight * dS * b.Q.Eval(phys[0], phys[1], phys[2])
		for i := range phi {
			out[i] += w * phi[i]
		}
	}
	return out, nil
}

// boundarySurfaceWeight is DenseMatrix::Weight for a 2×1, 3×1, or 3×2
// Jacobian. All three stored coordinates enter the tangents, so the weight
// of a vertical segment is its length.
func boundarySurfaceWeight(fe *FiniteElement, nodes [][3]float64, x, y, z float64) (float64, error) {
	dim := fe.dim
	if dim != 1 && dim != 2 {
		return 0, fmt.Errorf("discretize: boundary weight is not defined in dimension %d", dim)
	}
	raw := make([]float64, fe.ndof*dim)
	fe.evalDShape(x, y, z, raw)
	tang := make([][3]float64, dim)
	for k := 0; k < fe.ndof; k++ {
		for b := 0; b < dim; b++ {
			ds := raw[k*dim+b]
			if ds == 0 {
				continue
			}
			tang[b][0] += nodes[k][0] * ds
			tang[b][1] += nodes[k][1] * ds
			tang[b][2] += nodes[k][2] * ds
		}
	}
	var w float64
	if dim == 1 {
		w = norm3(tang[0])
	} else {
		w = norm3(cross3(tang[0], tang[1]))
	}
	if math.IsNaN(w) || math.IsInf(w, 0) {
		return 0, fmt.Errorf("discretize: boundary weight is not finite")
	}
	return w, nil
}

func norm3(v [3]float64) float64 {
	return math.Hypot(v[0], math.Hypot(v[1], v[2]))
}

func cross3(a, b [3]float64) [3]float64 {
	return [3]float64{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

// AssembleBoundaryLoad integrates q φ_i over boundary elements whose attribute
// a satisfies marker[a-1] != 0. marker's length is the mesh MaxBdrAttribute.
// The basis is the trace of the order-1 H1 element on boundary segments of a
// 2D mesh and boundary triangles of a 3D mesh. Dofs are the boundary vertices.
func AssembleBoundaryLoad(space *FiniteElementSpace, marker []int, coef Coefficient) (*linalg.Vector, error) {
	if space == nil || space.mesh == nil {
		return nil, fmt.Errorf("discretize: boundary load has no space")
	}
	if space.order != 1 {
		return nil, fmt.Errorf("discretize: boundary load uses the order-1 trace, space order is %d", space.order)
	}
	m := space.mesh
	if len(marker) != m.MaxBdrAttribute() {
		return nil, fmt.Errorf("discretize: boundary marker length %d, MaxBdrAttribute %d", len(marker), m.MaxBdrAttribute())
	}
	if coef == nil {
		return nil, fmt.Errorf("discretize: boundary linear form coefficient is nil")
	}
	nbe := m.NBE()
	if len(m.BdrGeom) != nbe || len(m.BdrAttr) != nbe {
		return nil, fmt.Errorf("discretize: boundary geometry, attribute, and vertex counts differ")
	}
	v := linalg.NewVector(space.ndofs)
	in := NewBoundaryLFIntegrator(coef)
	for i := 0; i < nbe; i++ {
		attr := m.BdrAttr[i]
		if attr < 1 || attr > len(marker) {
			return nil, fmt.Errorf("discretize: boundary element %d has attribute %d", i, attr)
		}
		if marker[attr-1] == 0 {
			continue
		}
		g := m.BdrGeom[i]
		if !boundaryShapeOK(m.Dimension(), g) {
			return nil, fmt.Errorf("discretize: boundary element %d has %s on a dimension-%d mesh", i, geomName(g), m.Dimension())
		}
		ids := m.BdrVerts[i]
		nodes := make([][3]float64, len(ids))
		for k, id := range ids {
			if id < 0 || id >= m.NV() || id >= space.ndofs {
				return nil, fmt.Errorf("discretize: boundary element %d references vertex %d", i, id)
			}
			nodes[k] = m.Vertices[id]
		}
		local, err := in.AssembleBoundaryElement(g, nodes)
		if err != nil {
			return nil, err
		}
		if len(local) != len(ids) {
			return nil, fmt.Errorf("discretize: boundary load has length %d, element has %d vertices", len(local), len(ids))
		}
		for a, dof := range ids {
			v.Set(dof, v.At(dof)+local[a])
		}
	}
	return v, nil
}

func boundaryShapeOK(meshDim int, g mesh.Geom) bool {
	return (meshDim == 2 && g == mesh.Segment) || (meshDim == 3 && g == mesh.Triangle)
}
