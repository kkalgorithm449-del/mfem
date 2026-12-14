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

// ElementMatrixIntegrator assembles a scalar element matrix of size NDof by NDof.
type ElementMatrixIntegrator interface {
	AssembleElementMatrix(fe *FiniteElement, T *IsoparametricTransformation) (*linalg.DenseMatrix, error)
}

// MassIntegrator assembles ∫ q φ_i φ_j det(J). A nil coefficient is 1.
type MassIntegrator struct {
	Q Coefficient
}

func NewMassIntegrator(q Coefficient) *MassIntegrator { return &MassIntegrator{Q: q} }

func (m *MassIntegrator) AssembleElementMatrix(fe *FiniteElement, T *IsoparametricTransformation) (*linalg.DenseMatrix, error) {
	el := linalg.NewDenseMatrix(fe.ndof, fe.ndof)
	err := integrateElement(fe, T, massOrder(fe, T), false, func(phi []float64, _ [][]float64, wdet float64, phys [3]float64) error {
		w := wdet * evalCoef(m.Q, phys, 1)
		for i := 0; i < fe.ndof; i++ {
			for j := 0; j < fe.ndof; j++ {
				el.Add(i, j, w*phi[i]*phi[j])
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return el, nil
}

// DiffusionIntegrator assembles ∫ q ∇φ_i · ∇φ_j det(J). A nil coefficient is 1.
// Quadrature order matches DiffusionIntegrator::GetRule.
type DiffusionIntegrator struct {
	Q Coefficient
}

func NewDiffusionIntegrator(q Coefficient) *DiffusionIntegrator {
	return &DiffusionIntegrator{Q: q}
}

func (d *DiffusionIntegrator) AssembleElementMatrix(fe *FiniteElement, T *IsoparametricTransformation) (*linalg.DenseMatrix, error) {
	el := linalg.NewDenseMatrix(fe.ndof, fe.ndof)
	err := integrateElement(fe, T, diffusionOrder(fe), true, func(_ []float64, g [][]float64, wdet float64, phys [3]float64) error {
		w := wdet * evalCoef(d.Q, phys, 1)
		for i := 0; i < fe.ndof; i++ {
			for j := 0; j < fe.ndof; j++ {
				dot := 0.0
				for a := 0; a < fe.dim; a++ {
					dot += g[i][a] * g[j][a]
				}
				el.Add(i, j, w*dot)
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return el, nil
}

// ElasticityIntegrator assembles isotropic linear elasticity,
// ∫ λ div(u) div(v) + μ (∇u:∇v + ∇u:(∇v)^T), with vector dofs ordered by
// component (all x-dofs, then all y-dofs, then all z-dofs).
type ElasticityIntegrator struct {
	Lambda Coefficient
	Mu     Coefficient
}

func NewElasticityIntegrator(lambda, mu Coefficient) *ElasticityIntegrator {
	return &ElasticityIntegrator{Lambda: lambda, Mu: mu}
}

func (e *ElasticityIntegrator) AssembleElementMatrix(fe *FiniteElement, T *IsoparametricTransformation) (*linalg.DenseMatrix, error) {
	if e.Lambda == nil || e.Mu == nil {
		return nil, fmt.Errorf("discretize: elasticity lambda and mu are required")
	}
	nd := fe.ndof
	dim := fe.dim
	el := linalg.NewDenseMatrix(nd*dim, nd*dim)
	ord := 2 * orderGrad(T, fe)
	if ord < 0 {
		ord = 0
	}
	err := integrateElement(fe, T, ord, true, func(_ []float64, g [][]float64, wdet float64, phys [3]float64) error {
		L := e.Lambda.Eval(phys[0], phys[1], phys[2])
		M := e.Mu.Eval(phys[0], phys[1], phys[2])
		if L != 0 {
			for c := 0; c < dim; c++ {
				for i := 0; i < nd; i++ {
					di := g[i][c]
					ia := c*nd + i
					for f := 0; f < dim; f++ {
						for j := 0; j < nd; j++ {
							el.Add(ia, f*nd+j, L*wdet*di*g[j][f])
						}
					}
				}
			}
		}
		if M != 0 {
			for d := 0; d < dim; d++ {
				for k := 0; k < nd; k++ {
					for l := 0; l < nd; l++ {
						dot := 0.0
						for a := 0; a < dim; a++ {
							dot += g[k][a] * g[l][a]
						}
						el.Add(d*nd+k, d*nd+l, M*wdet*dot)
					}
				}
			}
			for ii := 0; ii < dim; ii++ {
				for jj := 0; jj < dim; jj++ {
					for kk := 0; kk < nd; kk++ {
						for ll := 0; ll < nd; ll++ {
							el.Add(nd*ii+kk, nd*jj+ll, M*wdet*g[kk][jj]*g[ll][ii])
						}
					}
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return el, nil
}

// BilinearForm assembles scalar mass and diffusion integrators into a sparse matrix.
type BilinearForm struct {
	space *FiniteElementSpace
	ints  []ElementMatrixIntegrator
	mat   *linalg.SparseMatrix
}

func NewBilinearForm(s *FiniteElementSpace) *BilinearForm {
	return &BilinearForm{space: s}
}

// AddDomainIntegrator appends a scalar element integrator.
// The previous matrix is dropped until the next Assemble.
func (bf *BilinearForm) AddDomainIntegrator(in ElementMatrixIntegrator) {
	bf.ints = append(bf.ints, in)
	bf.mat = nil
}

func (bf *BilinearForm) AddMass(q Coefficient) {
	bf.AddDomainIntegrator(NewMassIntegrator(q))
}

func (bf *BilinearForm) AddDiffusion(q Coefficient) {
	bf.AddDomainIntegrator(NewDiffusionIntegrator(q))
}

// Assemble rebuilds the sparse matrix and finalizes it.
func (bf *BilinearForm) Assemble() error {
	if bf.space == nil {
		return fmt.Errorf("discretize: bilinear form has no space")
	}
	n := bf.space.ndofs
	mat := linalg.NewSparseMatrix(n, n)
	for e := 0; e < bf.space.mesh.NE(); e++ {
		fe := bf.space.elementFE(e)
		T, err := bf.space.elementMap(e)
		if err != nil {
			return err
		}
		el := linalg.NewDenseMatrix(fe.ndof, fe.ndof)
		for _, in := range bf.ints {
			part, err := in.AssembleElementMatrix(fe, T)
			if err != nil {
				return err
			}
			if part.Height != fe.ndof || part.Width != fe.ndof {
				return fmt.Errorf("discretize: element matrix is %d x %d, element has %d scalar dofs", part.Height, part.Width, fe.ndof)
			}
			for i := 0; i < fe.ndof; i++ {
				for j := 0; j < fe.ndof; j++ {
					el.Add(i, j, part.At(i, j))
				}
			}
		}
		mat.AddSubMatrix(bf.space.elemDofs[e], bf.space.elemDofs[e], el)
	}
	mat.Finalize()
	bf.mat = mat
	return nil
}

// Matrix returns the last assembled matrix, or nil before a successful Assemble.
func (bf *BilinearForm) Matrix() *linalg.SparseMatrix { return bf.mat }

// ElasticityForm assembles a vector system of height Dim*TrueVSize.
// Unknowns are ordered by component: component c occupies [c*TrueVSize, (c+1)*TrueVSize).
type ElasticityForm struct {
	space *FiniteElementSpace
	in    *ElasticityIntegrator
	mat   *linalg.SparseMatrix
}

func NewElasticityForm(s *FiniteElementSpace, lambda, mu Coefficient) *ElasticityForm {
	return &ElasticityForm{space: s, in: NewElasticityIntegrator(lambda, mu)}
}

// Assemble rebuilds the elasticity matrix and finalizes it.
func (f *ElasticityForm) Assemble() error {
	if f.space == nil {
		return fmt.Errorf("discretize: elasticity form has no space")
	}
	dim := f.space.mesh.Dimension()
	n := dim * f.space.ndofs
	mat := linalg.NewSparseMatrix(n, n)
	for e := 0; e < f.space.mesh.NE(); e++ {
		fe := f.space.elementFE(e)
		T, err := f.space.elementMap(e)
		if err != nil {
			return err
		}
		el, err := f.in.AssembleElementMatrix(fe, T)
		if err != nil {
			return err
		}
		dofs := f.space.elemDofs[e]
		nd := len(dofs)
		rows := make([]int, nd*dim)
		for c := 0; c < dim; c++ {
			base := c * f.space.ndofs
			for i := 0; i < nd; i++ {
				rows[c*nd+i] = base + dofs[i]
			}
		}
		mat.AddSubMatrix(rows, rows, el)
	}
	mat.Finalize()
	f.mat = mat
	return nil
}

// Matrix returns the last assembled matrix, or nil before a successful Assemble.
func (f *ElasticityForm) Matrix() *linalg.SparseMatrix { return f.mat }

// Energy returns u · K u. u uses the same by-component ordering as Matrix.
func (f *ElasticityForm) Energy(u *linalg.Vector) (float64, error) {
	if f.mat == nil {
		return 0, fmt.Errorf("discretize: elasticity form is not assembled")
	}
	if u == nil || u.Size() != f.mat.Height() {
		return 0, fmt.Errorf("discretize: elasticity vector has the wrong size")
	}
	Au := linalg.NewVector(u.Size())
	f.mat.Mult(u, Au)
	return u.Dot(Au), nil
}
