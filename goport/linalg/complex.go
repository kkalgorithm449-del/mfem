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

package linalg

import "fmt"

// ComplexMatrix stores a complex dense matrix as two column-major float64
// parts. complex64 is not used. Entry (i,j) is Real(i,j) + i Imag(i,j).
type ComplexMatrix struct {
	Real *DenseMatrix
	Imag *DenseMatrix
}

func NewComplexMatrix(h, w int) *ComplexMatrix {
	return &ComplexMatrix{
		Real: NewDenseMatrix(h, w),
		Imag: NewDenseMatrix(h, w),
	}
}

func (m *ComplexMatrix) Height() int { return m.Real.Height }

func (m *ComplexMatrix) Width() int { return m.Real.Width }

func (m *ComplexMatrix) Set(i, j int, re, im float64) {
	m.Real.Set(i, j, re)
	m.Imag.Set(i, j, im)
}

func (m *ComplexMatrix) At(i, j int) (re, im float64) {
	return m.Real.At(i, j), m.Imag.At(i, j)
}

// ComplexMult returns A*B.
// Real(C) = Real(A) Real(B) - Imag(A) Imag(B)
// Imag(C) = Real(A) Imag(B) + Imag(A) Real(B)
func ComplexMult(A, B *ComplexMatrix) *ComplexMatrix {
	if A.Width() != B.Height() {
		panic(fmt.Sprintf("linalg: ComplexMult: columns of A (%d) must equal rows of B (%d)", A.Width(), B.Height()))
	}
	if A.Real.Height != A.Imag.Height || A.Real.Width != A.Imag.Width ||
		B.Real.Height != B.Imag.Height || B.Real.Width != B.Imag.Width {
		panic("linalg: ComplexMult: real and imaginary parts differ in size")
	}
	arbr := multDense(A.Real, B.Real)
	aibi := multDense(A.Imag, B.Imag)
	arbi := multDense(A.Real, B.Imag)
	aibr := multDense(A.Imag, B.Real)
	C := NewComplexMatrix(A.Height(), B.Width())
	for j := 0; j < C.Width(); j++ {
		for i := 0; i < C.Height(); i++ {
			C.Real.Set(i, j, arbr.At(i, j)-aibi.At(i, j))
			C.Imag.Set(i, j, arbi.At(i, j)+aibr.At(i, j))
		}
	}
	return C
}

func multDense(A, B *DenseMatrix) *DenseMatrix {
	if A.Width != B.Height {
		panic(fmt.Sprintf("linalg: dense multiply: columns of A (%d) must equal rows of B (%d)", A.Width, B.Height))
	}
	C := NewDenseMatrix(A.Height, B.Width)
	for j := 0; j < B.Width; j++ {
		for k := 0; k < A.Width; k++ {
			bkj := B.At(k, j)
			for i := 0; i < A.Height; i++ {
				C.Add(i, j, A.At(i, k)*bkj)
			}
		}
	}
	return C
}
