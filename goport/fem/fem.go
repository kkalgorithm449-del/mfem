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

// Package fem assembles order-1 H1 Poisson forms on triangles and squares.
// Quadrature and shape functions live in goport/fem/discretize. This package
// keeps the example-1 signatures from docs/ARCHITECTURE.md and calls that
// code for the triangle and square cases it already supports.
package fem

import (
	"fmt"
	"sort"

	"mfem.org/goport/fem/discretize"
	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

// Ready is true once this package implements the contract.
var Ready = true

// FiniteElementSpace is a scalar continuous H1 space. For the order-1
// triangles and squares this package accepts, dof i is mesh vertex i.
type FiniteElementSpace struct {
	inner *discretize.FiniteElementSpace
}

// NewH1Space builds an order-1 Lagrange space. order must be 1, the mesh
// dimension must be 2, and every element must be a triangle or a square.
func NewH1Space(m *mesh.Mesh, order int) (*FiniteElementSpace, error) {
	if m == nil {
		return nil, fmt.Errorf("fem: mesh is nil")
	}
	if order != 1 {
		return nil, fmt.Errorf("fem: H1 order %d is not supported", order)
	}
	if m.Dimension() != 2 {
		return nil, fmt.Errorf("fem: mesh dimension %d is not supported", m.Dimension())
	}
	if len(m.ElemGeom) != len(m.ElemVerts) {
		return nil, fmt.Errorf("fem: %d element geometries for %d elements", len(m.ElemGeom), len(m.ElemVerts))
	}
	for i, g := range m.ElemGeom {
		n := len(m.ElemVerts[i])
		switch g {
		case mesh.Triangle:
			if n != 3 {
				return nil, fmt.Errorf("fem: triangle %d has %d vertices", i, n)
			}
		case mesh.Square:
			if n != 4 {
				return nil, fmt.Errorf("fem: square %d has %d vertices", i, n)
			}
		default:
			return nil, fmt.Errorf("fem: element %d has geometry %d; only triangles and squares are supported", i, int(g))
		}
		for _, v := range m.ElemVerts[i] {
			if v < 0 || v >= m.NV() {
				return nil, fmt.Errorf("fem: element %d references vertex %d", i, v)
			}
		}
	}
	inner, err := discretize.NewH1Space(m, order)
	if err != nil {
		return nil, err
	}
	return &FiniteElementSpace{inner: inner}, nil
}

func (fs *FiniteElementSpace) Mesh() *mesh.Mesh { return fs.inner.Mesh() }

// TrueVSize is the number of vertices. Dof i is vertex i.
func (fs *FiniteElementSpace) TrueVSize() int { return fs.inner.TrueVSize() }

// EssentialTrueDofs returns sorted unique vertex dofs that lie on a boundary
// element whose attribute a satisfies a-1 < len(essBdr) && essBdr[a-1] != 0.
func (fs *FiniteElementSpace) EssentialTrueDofs(essBdr []int) []int {
	seen := make(map[int]struct{})
	m := fs.Mesh()
	nbe := len(m.BdrVerts)
	if len(m.BdrAttr) < nbe {
		nbe = len(m.BdrAttr)
	}
	for i := 0; i < nbe; i++ {
		a := m.BdrAttr[i]
		if a-1 < 0 || a-1 >= len(essBdr) || essBdr[a-1] == 0 {
			continue
		}
		for _, v := range m.BdrVerts[i] {
			seen[v] = struct{}{}
		}
	}
	ids := make([]int, 0, len(seen))
	for v := range seen {
		ids = append(ids, v)
	}
	sort.Ints(ids)
	return ids
}

// GridFunction stores nodal values for a space.
type GridFunction struct {
	space *FiniteElementSpace
	V     *linalg.Vector
}

func NewGridFunction(fs *FiniteElementSpace) *GridFunction {
	return &GridFunction{
		space: fs,
		V:     linalg.NewVector(fs.TrueVSize()),
	}
}

func (g *GridFunction) SetAll(v float64) { g.V.SetAll(v) }

func (g *GridFunction) Space() *FiniteElementSpace { return g.space }

// LinearForm is a load vector on a finite element space.
type LinearForm struct {
	space     *FiniteElementSpace
	form      *discretize.LinearForm
	coefs     []float64
	assembled bool
}

func NewLinearForm(fs *FiniteElementSpace) *LinearForm {
	return &LinearForm{
		space: fs,
		form:  discretize.NewLinearForm(fs.inner),
	}
}

// AddDomainLF adds a constant-coefficient domain source.
func (lf *LinearForm) AddDomainLF(coef float64) {
	lf.coefs = append(lf.coefs, coef)
	lf.assembled = false
}

// Assemble rebuilds the load vector from the domain integrators.
func (lf *LinearForm) Assemble() {
	form := discretize.NewLinearForm(lf.space.inner)
	if len(lf.coefs) > 0 {
		coef := 0.0
		for _, c := range lf.coefs {
			coef += c
		}
		form.AddDomainIntegrator(discretize.NewDomainLFIntegrator(discretize.ConstantCoefficient{Value: coef}))
	}
	if err := form.Assemble(); err != nil {
		panic(err)
	}
	lf.form = form
	lf.assembled = true
}

func (lf *LinearForm) Vector() *linalg.Vector { return lf.form.Vector() }

// BilinearForm is a stiffness matrix on a finite element space.
type BilinearForm struct {
	space     *FiniteElementSpace
	form      *discretize.BilinearForm
	diffusion []float64
	assembled bool
}

func NewBilinearForm(fs *FiniteElementSpace) *BilinearForm {
	return &BilinearForm{space: fs}
}

// AddDiffusion adds a constant-coefficient diffusion integrator.
func (bf *BilinearForm) AddDiffusion(coef float64) {
	bf.diffusion = append(bf.diffusion, coef)
	bf.form = nil
	bf.assembled = false
}

// Assemble builds the sparse matrix. A second call is a no-op until another
// integrator is added. Element matrices come from discretize.
func (bf *BilinearForm) Assemble() {
	if bf.assembled {
		return
	}
	form := discretize.NewBilinearForm(bf.space.inner)
	if len(bf.diffusion) > 0 {
		coef := 0.0
		for _, c := range bf.diffusion {
			coef += c
		}
		form.AddDiffusion(discretize.ConstantCoefficient{Value: coef})
	}
	if err := form.Assemble(); err != nil {
		panic(err)
	}
	bf.form = form
	bf.assembled = true
}

// Matrix returns the sparse matrix from the last Assemble.
// Before Assemble it is nil.
func (bf *BilinearForm) Matrix() *linalg.SparseMatrix {
	if bf.form == nil {
		return nil
	}
	return bf.form.Matrix()
}

// FormLinearSystem assembles if needed, copies x and b, finalizes the matrix,
// eliminates ess with a unit diagonal, and returns that matrix and the copies.
// x on entry holds the essential values.
func (bf *BilinearForm) FormLinearSystem(ess []int, x *GridFunction, b *LinearForm) (A *linalg.SparseMatrix, X, B *linalg.Vector) {
	if !bf.assembled {
		bf.Assemble()
	}
	if !b.assembled {
		b.Assemble()
	}
	X = x.V.Copy()
	B = b.Vector().Copy()
	A = bf.Matrix()
	A.Finalize()
	A.EliminateEssentialBC(ess, X, B)
	return A, X, B
}

// RecoverFEMSolution copies the eliminated solution X into the grid function.
func (bf *BilinearForm) RecoverFEMSolution(X *linalg.Vector, b *LinearForm, x *GridFunction) {
	if x.V.Size() != X.Size() {
		panic(fmt.Sprintf("fem: recovered solution has size %d, grid function has size %d", X.Size(), x.V.Size()))
	}
	copy(x.V.Data, X.Data)
}
