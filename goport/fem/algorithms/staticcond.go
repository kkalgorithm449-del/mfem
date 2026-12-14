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

	"mfem.org/goport/linalg"
)

// TriangleInteriorDofs is the number of interior Lagrange nodes on a
// triangle of the given order. The count is (order-1)*(order-2)/2.
// An order-1 triangle has no interior bubble, so static condensation does
// not remove unknowns from its three vertex dofs.
func TriangleInteriorDofs(order int) int {
	if order < 1 {
		return 0
	}
	return (order - 1) * (order - 2) / 2
}

// Schur is the static-condensation reduction of A x = b.
//
// Interior unknowns are eliminated by the Schur complement, which is the
// step StaticCondensation::AssembleMatrix, ReduceRHS, and ComputeSolution
// take in fem/staticcond.cpp:
//
//	S  = A_ee - A_ep A_pp^{-1} A_pe
//	sb = b_e  - A_ep A_pp^{-1} b_p
//	x_p = A_pp^{-1} (b_p - A_pe x_e)
//
// Boundary lists the complementary dof indices in increasing order.
// Interior is the eliminated index set, in the order that was requested.
// S and SB are the reduced system S x_e = SB, with x_e ordered as Boundary.
type Schur struct {
	Boundary []int
	Interior []int
	S        *linalg.DenseMatrix
	SB       []float64

	y  *linalg.DenseMatrix // A_pp^{-1} A_pe, size ni by nb
	zp []float64           // A_pp^{-1} b_p
}

// Condense eliminates interior from the square system A x = b.
// A and b are not modified. An empty interior leaves S as a copy of A.
func Condense(A *linalg.DenseMatrix, b []float64, interior []int) (*Schur, error) {
	if A == nil || A.Height != A.Width || A.Height < 0 || len(A.Data) != A.Height*A.Width {
		return nil, fmt.Errorf("algorithms: static condensation wants a square dense matrix")
	}
	n := A.Height
	if len(b) != n {
		return nil, fmt.Errorf("algorithms: right-hand side length %d, matrix size %d", len(b), n)
	}
	inSet := make(map[int]struct{}, len(interior))
	kept := make([]int, 0, len(interior))
	for _, i := range interior {
		if i < 0 || i >= n {
			return nil, fmt.Errorf("algorithms: interior dof %d is outside 0..%d", i, n-1)
		}
		if _, dup := inSet[i]; dup {
			return nil, fmt.Errorf("algorithms: interior dof %d is repeated", i)
		}
		inSet[i] = struct{}{}
		kept = append(kept, i)
	}
	boundary := make([]int, 0, n-len(kept))
	for i := 0; i < n; i++ {
		if _, ok := inSet[i]; !ok {
			boundary = append(boundary, i)
		}
	}

	nb, ni := len(boundary), len(kept)
	aee := linalg.NewDenseMatrix(nb, nb)
	aep := linalg.NewDenseMatrix(nb, ni)
	ape := linalg.NewDenseMatrix(ni, nb)
	app := linalg.NewDenseMatrix(ni, ni)
	be := make([]float64, nb)
	bp := make([]float64, ni)
	for i, bi := range boundary {
		be[i] = b[bi]
		for j, bj := range boundary {
			aee.Set(i, j, A.At(bi, bj))
		}
		for j, pj := range kept {
			aep.Set(i, j, A.At(bi, pj))
		}
	}
	for i, pi := range kept {
		bp[i] = b[pi]
		for j, bj := range boundary {
			ape.Set(i, j, A.At(pi, bj))
		}
		for j, pj := range kept {
			app.Set(i, j, A.At(pi, pj))
		}
	}

	var yData []float64
	zp := make([]float64, ni)
	if ni > 0 {
		lu, err := factorLU(app.Data, ni)
		if err != nil {
			return nil, err
		}
		yData, err = lu.solveMatrix(ape.Data, nb)
		if err != nil {
			return nil, err
		}
		zp, err = lu.solve(bp)
		if err != nil {
			return nil, err
		}
	}

	// S = A_ee - A_ep Y, sb = b_e - A_ep zp, with Y = A_pp^{-1} A_pe.
	s := linalg.NewDenseMatrix(nb, nb)
	sb := make([]float64, nb)
	for i := 0; i < nb; i++ {
		sb[i] = be[i]
		for t := 0; t < ni; t++ {
			sb[i] -= aep.At(i, t) * zp[t]
		}
		for j := 0; j < nb; j++ {
			v := aee.At(i, j)
			for t := 0; t < ni; t++ {
				v -= aep.At(i, t) * yData[t+j*ni]
			}
			s.Set(i, j, v)
		}
	}
	return &Schur{
		Boundary: boundary,
		Interior: kept,
		S:        s,
		SB:       sb,
		y:        &linalg.DenseMatrix{Data: yData, Height: ni, Width: nb},
		zp:       zp,
	}, nil
}

// SolveBoundary solves the reduced system S x_e = SB.
func (s *Schur) SolveBoundary() ([]float64, error) {
	if s == nil || s.S == nil {
		return nil, fmt.Errorf("algorithms: nil condensed system")
	}
	if s.S.Height == 0 {
		return []float64{}, nil
	}
	lu, err := factorLU(s.S.Data, s.S.Height)
	if err != nil {
		return nil, err
	}
	return lu.solve(s.SB)
}

// Recover scatters boundary values and rebuilds the eliminated unknowns
// x_p = zp - Y x_e. xBoundary is ordered as s.Boundary.
func (s *Schur) Recover(xBoundary []float64) ([]float64, error) {
	if s == nil {
		return nil, fmt.Errorf("algorithms: nil condensed system")
	}
	if len(xBoundary) != len(s.Boundary) {
		return nil, fmt.Errorf("algorithms: boundary solution length %d, want %d", len(xBoundary), len(s.Boundary))
	}
	n := len(s.Boundary) + len(s.Interior)
	x := make([]float64, n)
	for i, bi := range s.Boundary {
		x[bi] = xBoundary[i]
	}
	if len(s.Interior) > 0 && (s.y == nil || len(s.zp) != len(s.Interior) ||
		s.y.Height != len(s.Interior) || s.y.Width != len(s.Boundary)) {
		return nil, fmt.Errorf("algorithms: condensed system is missing interior factors")
	}
	for i, pi := range s.Interior {
		v := s.zp[i]
		for j := range s.Boundary {
			v -= s.y.At(i, j) * xBoundary[j]
		}
		x[pi] = v
	}
	return x, nil
}

// Solve solves the Schur system and recovers every unknown of the original system.
func (s *Schur) Solve() ([]float64, error) {
	xe, err := s.SolveBoundary()
	if err != nil {
		return nil, err
	}
	return s.Recover(xe)
}
