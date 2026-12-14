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

// Package fem assembles order-1 H1 Poisson forms. Signatures are fixed by
// docs/ARCHITECTURE.md.
package fem

import (
	"fmt"

	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

// Ready is true once this package implements the contract.
var Ready bool

// FiniteElementSpace is a scalar H1 space on a mesh.
type FiniteElementSpace struct {
	mesh *mesh.Mesh
}

func NewH1Space(m *mesh.Mesh, order int) (*FiniteElementSpace, error) {
	if err := stubErr("NewH1Space"); err != nil {
		return nil, err
	}
	return &FiniteElementSpace{mesh: m}, nil
}

func (fs *FiniteElementSpace) Mesh() *mesh.Mesh { return fs.mesh }

func (fs *FiniteElementSpace) TrueVSize() int {
	stub("TrueVSize")
	return 0
}

func (fs *FiniteElementSpace) EssentialTrueDofs(essBdr []int) []int {
	stub("EssentialTrueDofs")
	return nil
}

// GridFunction stores nodal values for a space.
type GridFunction struct {
	space *FiniteElementSpace
	V     *linalg.Vector
}

func NewGridFunction(fs *FiniteElementSpace) *GridFunction {
	stub("NewGridFunction")
	return &GridFunction{space: fs}
}

func (g *GridFunction) SetAll(v float64) { stub("GridFunction.SetAll") }

func (g *GridFunction) Space() *FiniteElementSpace { return g.space }

// LinearForm is a load vector.
type LinearForm struct{}

func NewLinearForm(fs *FiniteElementSpace) *LinearForm {
	stub("NewLinearForm")
	return &LinearForm{}
}

func (lf *LinearForm) AddDomainLF(coef float64) { stub("AddDomainLF") }

func (lf *LinearForm) Assemble() { stub("LinearForm.Assemble") }

func (lf *LinearForm) Vector() *linalg.Vector {
	stub("LinearForm.Vector")
	return nil
}

// BilinearForm is a stiffness matrix.
type BilinearForm struct{}

func NewBilinearForm(fs *FiniteElementSpace) *BilinearForm {
	stub("NewBilinearForm")
	return &BilinearForm{}
}

func (bf *BilinearForm) AddDiffusion(coef float64) { stub("AddDiffusion") }

func (bf *BilinearForm) Assemble() { stub("BilinearForm.Assemble") }

func (bf *BilinearForm) Matrix() *linalg.SparseMatrix {
	stub("Matrix")
	return nil
}

func (bf *BilinearForm) FormLinearSystem(ess []int, x *GridFunction, b *LinearForm) (*linalg.SparseMatrix, *linalg.Vector, *linalg.Vector) {
	stub("FormLinearSystem")
	return nil, nil, nil
}

func (bf *BilinearForm) RecoverFEMSolution(X *linalg.Vector, b *LinearForm, x *GridFunction) {
	stub("RecoverFEMSolution")
}

func stub(name string) {
	if Ready {
		return
	}
	panic(fmt.Sprintf("goport/fem: %s is still a contract stub", name))
}

func stubErr(name string) error {
	if Ready {
		return nil
	}
	return fmt.Errorf("goport/fem: %s is still a contract stub", name)
}
