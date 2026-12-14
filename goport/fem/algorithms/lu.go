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
	"math"
)

// denseLU is an in-place PA=LU factorization with partial pivoting.
// a is column-major with leading dimension n. swap[k] is the row exchanged
// with row k at elimination step k. Multipliers sit strictly below the
// diagonal. The diagonal belongs to U.
type denseLU struct {
	n    int
	a    []float64
	swap []int
}

func factorLU(a []float64, n int) (*denseLU, error) {
	if n < 0 || len(a) != n*n {
		return nil, fmt.Errorf("algorithms: LU wants an %d by %d matrix", n, n)
	}
	lu := &denseLU{n: n, a: append([]float64(nil), a...), swap: make([]int, n)}
	for k := 0; k < n; k++ {
		pivot := k
		max := math.Abs(lu.a[k+k*n])
		for i := k + 1; i < n; i++ {
			v := math.Abs(lu.a[i+k*n])
			if v > max {
				max = v
				pivot = i
			}
		}
		lu.swap[k] = pivot
		if max == 0 || math.IsNaN(max) || math.IsInf(max, 0) {
			return nil, fmt.Errorf("algorithms: dense matrix is singular")
		}
		if pivot != k {
			for j := 0; j < n; j++ {
				lu.a[k+j*n], lu.a[pivot+j*n] = lu.a[pivot+j*n], lu.a[k+j*n]
			}
		}
		diag := lu.a[k+k*n]
		for i := k + 1; i < n; i++ {
			lu.a[i+k*n] /= diag
			lik := lu.a[i+k*n]
			for j := k + 1; j < n; j++ {
				lu.a[i+j*n] -= lik * lu.a[k+j*n]
			}
		}
	}
	return lu, nil
}

// solve returns A^{-1} b. b is not modified. An empty system returns an empty vector.
func (lu *denseLU) solve(b []float64) ([]float64, error) {
	n := lu.n
	if len(b) != n {
		return nil, fmt.Errorf("algorithms: LU right-hand side has length %d, want %d", len(b), n)
	}
	if n == 0 {
		return []float64{}, nil
	}
	y := append([]float64(nil), b...)
	for k := 0; k < n; k++ {
		p := lu.swap[k]
		y[k], y[p] = y[p], y[k]
	}
	for i := 0; i < n; i++ {
		s := y[i]
		for j := 0; j < i; j++ {
			s -= lu.a[i+j*n] * y[j]
		}
		y[i] = s
	}
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		s := y[i]
		for j := i + 1; j < n; j++ {
			s -= lu.a[i+j*n] * x[j]
		}
		diag := lu.a[i+i*n]
		if diag == 0 || math.IsNaN(diag) || math.IsInf(diag, 0) {
			return nil, fmt.Errorf("algorithms: dense matrix is singular")
		}
		x[i] = s / diag
	}
	return x, nil
}

// solveMatrix returns A^{-1} B, with B column-major n by nrhs.
func (lu *denseLU) solveMatrix(B []float64, nrhs int) ([]float64, error) {
	n := lu.n
	if nrhs < 0 || len(B) != n*nrhs {
		return nil, fmt.Errorf("algorithms: LU right-hand block has shape %d by %d", n, nrhs)
	}
	out := make([]float64, n*nrhs)
	for j := 0; j < nrhs; j++ {
		col, err := lu.solve(B[j*n : (j+1)*n])
		if err != nil {
			return nil, err
		}
		copy(out[j*n:(j+1)*n], col)
	}
	return out, nil
}
