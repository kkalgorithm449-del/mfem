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

	"mfem.org/goport/linalg"
)

// ElementVectorIntegrator assembles a scalar element load vector.
type ElementVectorIntegrator interface {
	AssembleRHSElementVect(fe *FiniteElement, T *IsoparametricTransformation) ([]float64, error)
}

// DomainLFIntegrator assembles ∫ q φ_i det(J). q is required.
// The quadrature order is 2 * element order, matching DomainLFIntegrator's
// default a = 2, b = 0.
type DomainLFIntegrator struct {
	Q Coefficient
}

func NewDomainLFIntegrator(q Coefficient) *DomainLFIntegrator {
	return &DomainLFIntegrator{Q: q}
}

func (d *DomainLFIntegrator) AssembleRHSElementVect(fe *FiniteElement, T *IsoparametricTransformation) ([]float64, error) {
	if d.Q == nil {
		return nil, fmt.Errorf("discretize: domain linear form coefficient is nil")
	}
	out := make([]float64, fe.ndof)
	err := integrateElement(fe, T, 2*fe.order, false, func(phi []float64, _ [][]float64, wdet float64, phys [3]float64) error {
		w := wdet * d.Q.Eval(phys[0], phys[1], phys[2])
		for i := range phi {
			out[i] += w * phi[i]
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// LinearForm is a scalar load vector on a finite element space.
type LinearForm struct {
	space *FiniteElementSpace
	ints  []ElementVectorIntegrator
	v     *linalg.Vector
}

func NewLinearForm(s *FiniteElementSpace) *LinearForm {
	n := 0
	if s != nil {
		n = s.ndofs
	}
	return &LinearForm{space: s, v: linalg.NewVector(n)}
}

// AddDomainIntegrator appends a domain load. The stored vector is stale
// until the next Assemble.
func (lf *LinearForm) AddDomainIntegrator(in ElementVectorIntegrator) {
	lf.ints = append(lf.ints, in)
}

// Assemble rebuilds the load vector from the domain integrators.
func (lf *LinearForm) Assemble() error {
	if lf.space == nil {
		return fmt.Errorf("discretize: linear form has no space")
	}
	v := linalg.NewVector(lf.space.ndofs)
	for e := 0; e < lf.space.mesh.NE(); e++ {
		fe := lf.space.elementFE(e)
		T, err := lf.space.elementMap(e)
		if err != nil {
			return err
		}
		dofs := lf.space.elemDofs[e]
		for _, in := range lf.ints {
			local, err := in.AssembleRHSElementVect(fe, T)
			if err != nil {
				return err
			}
			if len(local) != len(dofs) {
				return fmt.Errorf("discretize: load vector has length %d, element has %d dofs", len(local), len(dofs))
			}
			for a, dof := range dofs {
				v.Set(dof, v.At(dof)+local[a])
			}
		}
	}
	lf.v = v
	return nil
}

// Vector returns the load from the last successful Assemble.
// Before Assemble it is a zero vector of length TrueVSize.
func (lf *LinearForm) Vector() *linalg.Vector { return lf.v }
