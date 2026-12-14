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
// example 1. Signatures are fixed by docs/ARCHITECTURE.md.
package linalg

import "fmt"

// Ready is true once this package implements the contract.
var Ready bool

// Vector is a dense host vector. Data is zero filled by NewVector.
type Vector struct {
	Data []float64
}

func NewVector(n int) *Vector {
	return &Vector{Data: make([]float64, n)}
}

func (v *Vector) Size() int { return len(v.Data) }

func (v *Vector) At(i int) float64 { return v.Data[i] }

func (v *Vector) Set(i int, x float64) { v.Data[i] = x }

func (v *Vector) SetAll(x float64) {
	for i := range v.Data {
		v.Data[i] = x
	}
}

func (v *Vector) Scale(a float64) {
	stub("Vector.Scale")
}

func (v *Vector) Dot(other *Vector) float64 {
	stub("Vector.Dot")
	return 0
}

func (v *Vector) Norml2() float64 {
	stub("Vector.Norml2")
	return 0
}

func (v *Vector) Add(alpha float64, other *Vector) {
	stub("Vector.Add")
}

func (v *Vector) Copy() *Vector {
	out := NewVector(v.Size())
	copy(out.Data, v.Data)
	return out
}

// Operator is a linear map y = A x.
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

// DenseMatrix is column-major. Entry (i,j) lives at Data[i+j*Height].
type DenseMatrix struct {
	Data          []float64
	Height, Width int
}

func NewDenseMatrix(h, w int) *DenseMatrix {
	return &DenseMatrix{Data: make([]float64, h*w), Height: h, Width: w}
}

func (m *DenseMatrix) At(i, j int) float64 { return m.Data[i+j*m.Height] }

func (m *DenseMatrix) Set(i, j int, v float64) { m.Data[i+j*m.Height] = v }

func (m *DenseMatrix) Add(i, j int, v float64) { m.Data[i+j*m.Height] += v }

const (
	DiagZero = 0
	DiagOne  = 1
	DiagKeep = 2
)

// SparseMatrix is a CSR matrix after Finalize.
type SparseMatrix struct {
	I, J []int
	Data []float64
	h, w int
}

func NewSparseMatrix(height, width int) *SparseMatrix {
	return &SparseMatrix{h: height, w: width}
}

func (m *SparseMatrix) Height() int { return m.h }

func (m *SparseMatrix) Width() int { return m.w }

func (m *SparseMatrix) Add(i, j int, v float64) { stub("SparseMatrix.Add") }

func (m *SparseMatrix) Finalize() { stub("SparseMatrix.Finalize") }

func (m *SparseMatrix) At(i, j int) float64 {
	stub("SparseMatrix.At")
	return 0
}

func (m *SparseMatrix) Mult(x, y *Vector) { stub("SparseMatrix.Mult") }

func (m *SparseMatrix) AddSubMatrix(rows, cols []int, sub *DenseMatrix) {
	stub("SparseMatrix.AddSubMatrix")
}

func (m *SparseMatrix) GaussSeidelForward(x, y *Vector) {
	stub("SparseMatrix.GaussSeidelForward")
}

func (m *SparseMatrix) GaussSeidelBackward(x, y *Vector) {
	stub("SparseMatrix.GaussSeidelBackward")
}

func (m *SparseMatrix) EliminateEssentialBC(ess []int, x, b *Vector) {
	stub("SparseMatrix.EliminateEssentialBC")
}

func CG(A Operator, b, x *Vector, printIter, maxIter int, rtol, atol float64) (int, bool) {
	stub("CG")
	return 0, false
}

func PCG(A Operator, prec Solver, b, x *Vector, printIter, maxIter int, rtol, atol float64) (int, bool) {
	stub("PCG")
	return 0, false
}

// GSSmoother applies one symmetric Gauss-Seidel sweep from a zero guess.
type GSSmoother struct{}

func NewGSSmoother(m *SparseMatrix) *GSSmoother { return &GSSmoother{} }

func (g *GSSmoother) Height() int {
	stub("GSSmoother.Height")
	return 0
}

func (g *GSSmoother) Width() int {
	stub("GSSmoother.Width")
	return 0
}

func (g *GSSmoother) SetOperator(op Operator) { stub("GSSmoother.SetOperator") }

func (g *GSSmoother) Mult(x, y *Vector) { stub("GSSmoother.Mult") }

func stub(name string) {
	if Ready {
		return
	}
	panic(fmt.Sprintf("goport/linalg: %s is still a contract stub", name))
}
