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

import (
	"fmt"
	"math"
)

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

// Solve returns x such that A x = b by Gaussian elimination with partial pivoting.
// n = Height must be at most 8. A and b are left unchanged.
// The pivot in column k is the largest remaining entry in that column.
func (m *DenseMatrix) Solve(b *Vector) *Vector {
	n := m.Height
	if m.Width != n {
		panic(fmt.Sprintf("linalg: DenseMatrix.Solve: matrix must be square, not %d x %d", m.Height, m.Width))
	}
	if n > 8 {
		panic(fmt.Sprintf("linalg: DenseMatrix.Solve: n must be <= 8, got %d", n))
	}
	if b == nil || b.Size() != n {
		panic("linalg: DenseMatrix.Solve: rhs size does not match the matrix")
	}
	if len(m.Data) < n*n {
		panic("linalg: DenseMatrix.Solve: data length is shorter than height*width")
	}
	x := b.Copy()
	if n == 0 {
		return x
	}
	a := make([]float64, n*n)
	copy(a, m.Data[:n*n])
	for k := 0; k < n; k++ {
		piv := k
		maxa := math.Abs(a[k+k*n])
		for i := k + 1; i < n; i++ {
			if v := math.Abs(a[i+k*n]); v > maxa {
				maxa = v
				piv = i
			}
		}
		if maxa == 0 || math.IsNaN(maxa) || math.IsInf(maxa, 0) {
			panic(fmt.Sprintf("linalg: DenseMatrix.Solve: singular matrix at column %d", k))
		}
		if piv != k {
			for j := 0; j < n; j++ {
				a[k+j*n], a[piv+j*n] = a[piv+j*n], a[k+j*n]
			}
			x.Data[k], x.Data[piv] = x.Data[piv], x.Data[k]
		}
		akk := a[k+k*n]
		for i := k + 1; i < n; i++ {
			f := a[i+k*n] / akk
			a[i+k*n] = f
			for j := k + 1; j < n; j++ {
				a[i+j*n] -= f * a[k+j*n]
			}
			x.Data[i] -= f * x.Data[k]
		}
	}
	for i := n - 1; i >= 0; i-- {
		sum := x.Data[i]
		for j := i + 1; j < n; j++ {
			sum -= a[i+j*n] * x.Data[j]
		}
		diag := a[i+i*n]
		if diag == 0 || math.IsNaN(diag) || math.IsInf(diag, 0) {
			panic(fmt.Sprintf("linalg: DenseMatrix.Solve: singular matrix at column %d", i))
		}
		x.Data[i] = sum / diag
	}
	return x
}
