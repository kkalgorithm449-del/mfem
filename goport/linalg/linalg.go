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

// Package linalg is the serial vector, matrix, and Krylov subset used by
// example 1, plus dense factorization, Jacobi smoothing, MINRES, GMRES,
// block operators, a small complex matrix, and forward Euler / RK4.
//
// External-library wrappers named by Unimplemented are not ported and have
// no numerical stand-ins. Signatures fixed by docs/ARCHITECTURE.md stay as
// they are. Ready stays true.
//
// CG and PCG keep MFEM's squared energy tolerance. MINRES and GMRES stop on
// the Euclidean relative residual ||r||/||b|| instead. See those functions.
package linalg

// Ready is true once this package implements the contract.
var Ready = true

// Operator is a linear map y = A x. Mult overwrites y.
type Operator interface {
	Height() int
	Width() int
	Mult(x, y *Vector)
}

// Solver applies an approximate inverse.
type Solver interface {
	Operator
	SetOperator(op Operator)
}

const (
	DiagZero = 0
	DiagOne  = 1
	DiagKeep = 2
)

var (
	_ Operator = (*SparseMatrix)(nil)
	_ Operator = (*GSSmoother)(nil)
	_ Solver   = (*GSSmoother)(nil)
	_ Operator = (*DSmoother)(nil)
	_ Solver   = (*DSmoother)(nil)
	_ Operator = (*BlockOperator)(nil)
)
