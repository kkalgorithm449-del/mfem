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
	"sort"
)

// SparseMatrix stores a CSR matrix after Finalize.
// Before Finalize, entries accumulate in acc and I, J, and Data are unused.
type SparseMatrix struct {
	I, J []int
	Data []float64

	h, w      int
	acc       []map[int]float64
	finalized bool
}

func NewSparseMatrix(height, width int) *SparseMatrix {
	return &SparseMatrix{
		h:   height,
		w:   width,
		acc: make([]map[int]float64, height),
	}
}

func (m *SparseMatrix) Height() int { return m.h }

func (m *SparseMatrix) Width() int { return m.w }

func (m *SparseMatrix) Add(i, j int, v float64) {
	if m.finalized {
		panic("linalg: SparseMatrix.Add after Finalize is not supported")
	}
	if i < 0 || j < 0 || i >= m.h || j >= m.w {
		panic(fmt.Sprintf("linalg: SparseMatrix.Add(%d, %d) outside %d x %d matrix", i, j, m.h, m.w))
	}
	if m.acc[i] == nil {
		m.acc[i] = make(map[int]float64)
	}
	m.acc[i][j] += v
}

// Finalize converts accumulated entries to CSR. Column indices in each row
// are sorted, and duplicate contributions have already been summed.
func (m *SparseMatrix) Finalize() {
	if m.finalized {
		return
	}
	m.I = make([]int, m.h+1)
	for i := 0; i < m.h; i++ {
		m.I[i+1] = m.I[i] + len(m.acc[i])
	}
	nnz := m.I[m.h]
	m.J = make([]int, nnz)
	m.Data = make([]float64, nnz)
	cols := make([]int, 0)
	for i := 0; i < m.h; i++ {
		cols = cols[:0]
		for c := range m.acc[i] {
			cols = append(cols, c)
		}
		sort.Ints(cols)
		p := m.I[i]
		for _, c := range cols {
			m.J[p] = c
			m.Data[p] = m.acc[i][c]
			p++
		}
	}
	m.acc = nil
	m.finalized = true
}

func (m *SparseMatrix) requireFinalized(op string) {
	if !m.finalized {
		panic("linalg: SparseMatrix." + op + " requires Finalize")
	}
}

func (m *SparseMatrix) At(i, j int) float64 {
	m.requireFinalized("At")
	if i < 0 || j < 0 || i >= m.h || j >= m.w {
		panic(fmt.Sprintf("linalg: SparseMatrix.At(%d, %d) outside %d x %d matrix", i, j, m.h, m.w))
	}
	lo, hi := m.I[i], m.I[i+1]
	row := m.J[lo:hi]
	k := sort.SearchInts(row, j)
	if k < len(row) && row[k] == j {
		return m.Data[lo+k]
	}
	return 0
}

// Mult overwrites y with A x.
func (m *SparseMatrix) Mult(x, y *Vector) {
	m.requireFinalized("Mult")
	if x.Size() != m.w || y.Size() != m.h {
		panic("linalg: SparseMatrix.Mult: vector sizes do not match the matrix")
	}
	for i := 0; i < m.h; i++ {
		sum := 0.0
		for p := m.I[i]; p < m.I[i+1]; p++ {
			sum += m.Data[p] * x.Data[m.J[p]]
		}
		y.Data[i] = sum
	}
}

// AddSubMatrix accumulates sub(a,b) into entry (rows[a], cols[b]).
// sub is column-major.
func (m *SparseMatrix) AddSubMatrix(rows, cols []int, sub *DenseMatrix) {
	for a := range rows {
		for b := range cols {
			m.Add(rows[a], cols[b], sub.At(a, b))
		}
	}
}

func (m *SparseMatrix) GaussSeidelForward(x, y *Vector) {
	m.gaussSeidel(x, y, true)
}

func (m *SparseMatrix) GaussSeidelBackward(x, y *Vector) {
	m.gaussSeidel(x, y, false)
}

func (m *SparseMatrix) gaussSeidel(x, y *Vector, forward bool) {
	op := "GaussSeidelForward"
	if !forward {
		op = "GaussSeidelBackward"
	}
	m.requireFinalized(op)
	if m.h != m.w {
		panic("linalg: " + op + " requires a square matrix")
	}
	if x.Size() != m.h || y.Size() != m.h {
		panic("linalg: " + op + ": vector sizes do not match the matrix")
	}
	i := 0
	end := m.h
	step := 1
	if !forward {
		i = m.h - 1
		end = -1
		step = -1
	}
	for ; i != end; i += step {
		sum := 0.0
		diag := 0.0
		hasDiag := false
		for p := m.I[i]; p < m.I[i+1]; p++ {
			c := m.J[p]
			if c == i {
				diag = m.Data[p]
				hasDiag = true
				continue
			}
			sum += m.Data[p] * y.Data[c]
		}
		if hasDiag && diag != 0 {
			y.Data[i] = (x.Data[i] - sum) / diag
			continue
		}
		// A zero (or missing) diagonal with a consistent residual keeps y[i] = x[i].
		if x.Data[i] == sum {
			y.Data[i] = x.Data[i]
			continue
		}
		dir := "forward"
		if !forward {
			dir = "backward"
		}
		panic(fmt.Sprintf("linalg: Gauss-Seidel %s: zero diagonal in row %d with inconsistent residual (rhs %g, off-diagonal sum %g)", dir, i, x.Data[i], sum))
	}
}

// EliminateEssentialBC enforces x[ess] by symmetric elimination with DiagOne.
// For every essential i and every non-essential j, b[j] -= A[j,i]*x[i].
// Row i and column i are then cleared, A[i,i] is set to 1, and b[i] = x[i].
// Column contributions are read before any entry is cleared, so several
// essential dofs in the same row all update b.
func (m *SparseMatrix) EliminateEssentialBC(ess []int, x, b *Vector) {
	if !m.finalized {
		m.Finalize()
	}
	if x.Size() != m.h || b.Size() != m.h {
		panic("linalg: EliminateEssentialBC: x and b must have length equal to the matrix height")
	}
	essFlag := make([]bool, m.h)
	// Snapshot Dirichlet values first so a shared x/b buffer cannot drop them.
	xess := make([]float64, m.h)
	for _, i := range ess {
		if i < 0 || i >= m.h || i >= m.w {
			panic(fmt.Sprintf("linalg: EliminateEssentialBC: dof %d outside %d x %d matrix", i, m.h, m.w))
		}
		essFlag[i] = true
		xess[i] = x.At(i)
	}

	for j := 0; j < m.h; j++ {
		if essFlag[j] {
			continue
		}
		for p := m.I[j]; p < m.I[j+1]; p++ {
			i := m.J[p]
			if i >= 0 && i < m.h && essFlag[i] {
				b.Data[j] -= m.Data[p] * xess[i]
			}
		}
	}

	var missing []int
	for i := 0; i < m.h; i++ {
		if !essFlag[i] {
			for p := m.I[i]; p < m.I[i+1]; p++ {
				if col := m.J[p]; col >= 0 && col < m.h && essFlag[col] {
					m.Data[p] = 0
				}
			}
			continue
		}
		hasDiag := false
		for p := m.I[i]; p < m.I[i+1]; p++ {
			if m.J[p] == i {
				m.Data[p] = 1
				hasDiag = true
			} else {
				m.Data[p] = 0
			}
		}
		if !hasDiag {
			missing = append(missing, i)
		}
		b.Data[i] = xess[i]
	}
	m.insertUnitDiags(missing)
}

// insertUnitDiags adds a unit diagonal to rows that do not already store one.
// Existing entries, including explicit zeros, stay in sorted column order.
func (m *SparseMatrix) insertUnitDiags(rows []int) {
	if len(rows) == 0 {
		return
	}
	need := make([]bool, m.h)
	for _, i := range rows {
		need[i] = true
	}
	I := make([]int, m.h+1)
	J := make([]int, 0, len(m.J)+len(rows))
	data := make([]float64, 0, len(m.J)+len(rows))
	for i := 0; i < m.h; i++ {
		I[i] = len(J)
		placed := false
		for p := m.I[i]; p < m.I[i+1]; p++ {
			col := m.J[p]
			if need[i] && !placed && col > i {
				J = append(J, i)
				data = append(data, 1)
				placed = true
			}
			J = append(J, col)
			data = append(data, m.Data[p])
			if col == i {
				placed = true
			}
		}
		if need[i] && !placed {
			J = append(J, i)
			data = append(data, 1)
		}
	}
	I[m.h] = len(J)
	m.I = I
	m.J = J
	m.Data = data
}
