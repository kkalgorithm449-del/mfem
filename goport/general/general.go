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

// Package general holds CSR tables, integer sets, and the small numeric
// helpers used by mesh and degree-of-freedom code. Signatures of Table,
// PairHash, MaxInt, and UniqueSorted are fixed by docs/ARCHITECTURE.md.
//
// Entry points that only call CUDA, HIP, OCCA, RAJA, Umpire, Enzyme, ADIOS2,
// or tinyxml2 are not implemented. Their names are listed in Unimplemented.
// mfem_error aborts in C++; Errorf returns an error instead.
package general

import "sort"

// Ready is true once this package implements the contract.
var Ready = true

// Table is a CSR connectivity table.
//
// Build protocol, matching MFEM Table:
//
//	MakeI, then AddAColumnInRow / AddColumnsInRow, then MakeJ,
//	then AddConnection (rows may be filled in any order), then ShiftUpI.
//
// After ShiftUpI, I is a CSR row pointer with I[0] == 0 and Row is valid.
type Table struct {
	I []int // row pointers, length Size+1 after the table is built
	J []int // column indices
}

// NewTable returns an empty table.
func NewTable() *Table { return &Table{} }

// Size returns the number of rows. An empty table has size 0.
func (t *Table) Size() int {
	if len(t.I) == 0 {
		return 0
	}
	return len(t.I) - 1
}

// RowSize returns the number of columns in finished row i.
func (t *Table) RowSize(i int) int {
	return t.I[i+1] - t.I[i]
}

// Row returns the columns of finished row i. The slice aliases J and is
// invalidated by later mutation of the table.
func (t *Table) Row(i int) []int {
	return t.J[t.I[i]:t.I[i+1]]
}

// MakeI sets the row count to nrows and zeroes I with length nrows+1.
func (t *Table) MakeI(nrows int) {
	t.I = make([]int, nrows+1)
	t.J = nil
}

// AddAColumnInRow increments the connection counter stored in I[r].
func (t *Table) AddAColumnInRow(r int) {
	t.I[r]++
}

// AddColumnsInRow adds ncol to the connection counter stored in I[r].
func (t *Table) AddColumnsInRow(r, ncol int) {
	t.I[r] += ncol
}

// MakeJ turns per-row counters into write cursors and allocates J.
// After it returns, I[i] is the next slot for row i and I[nrows] is the
// total number of connections.
func (t *Table) MakeJ() {
	nrows := t.Size()
	k := 0
	for i := 0; i < nrows; i++ {
		j := t.I[i]
		t.I[i] = k
		k += j
	}
	t.I[nrows] = k
	t.J = make([]int, k)
}

// AddConnection writes c at the current cursor for row r and advances it.
func (t *Table) AddConnection(r, c int) {
	t.J[t.I[r]] = c
	t.I[r]++
}

// ShiftUpI moves the advanced cursors up so I is a CSR row pointer
// with I[0] == 0.
func (t *Table) ShiftUpI() {
	nrows := t.Size()
	for i := nrows; i > 0; i-- {
		t.I[i] = t.I[i-1]
	}
	t.I[0] = 0
}

// Finalize drops every column equal to -1 and compacts the rows.
// Surviving columns keep their relative order. The table is left unchanged
// when J contains no -1, so a second call is a no-op.
func (t *Table) Finalize() {
	nrows := t.Size()
	if len(t.I) < nrows+1 {
		return
	}
	nnz := t.I[nrows]
	kept := 0
	for i := 0; i < nnz; i++ {
		if t.J[i] != -1 {
			kept++
		}
	}
	if kept == nnz {
		return
	}
	newJ := make([]int, kept)
	n := 0
	for r := 0; r < nrows; r++ {
		start := t.I[r]
		end := t.I[r+1]
		t.I[r] = n
		for j := start; j < end; j++ {
			if t.J[j] != -1 {
				newJ[n] = t.J[j]
				n++
			}
		}
	}
	t.I[nrows] = n
	if n < len(newJ) {
		newJ = newJ[:n]
	}
	t.J = newJ
}

// SortRows sorts each finished row into ascending column order.
// Duplicate columns are kept. Call it only after ShiftUpI or an equivalent
// finished CSR.
func (t *Table) SortRows() {
	nrows := t.Size()
	for r := 0; r < nrows; r++ {
		sort.Ints(t.J[t.I[r]:t.I[r+1]])
	}
}

// MakeFromPairs builds a finished table whose row r contains every cols[k]
// with rows[k] == r, sorted and with duplicates removed.
func MakeFromPairs(nrows int, rows, cols []int) *Table {
	if nrows < 0 {
		nrows = 0
	}
	n := len(rows)
	if len(cols) < n {
		n = len(cols)
	}
	buckets := make([][]int, nrows)
	for k := 0; k < n; k++ {
		r := rows[k]
		if r < 0 || r >= nrows {
			continue
		}
		buckets[r] = append(buckets[r], cols[k])
	}
	uniq := make([][]int, nrows)
	nnz := 0
	for r := 0; r < nrows; r++ {
		uniq[r] = UniqueSorted(buckets[r])
		nnz += len(uniq[r])
	}
	t := &Table{
		I: make([]int, nrows+1),
		J: make([]int, nnz),
	}
	pos := 0
	for r := 0; r < nrows; r++ {
		t.I[r] = pos
		copy(t.J[pos:], uniq[r])
		pos += len(uniq[r])
	}
	t.I[nrows] = pos
	return t
}

// pairKey is an unordered vertex pair stored with the smaller vertex first.
type pairKey struct {
	lo, hi int
}

func canonPair(a, b int) pairKey {
	if a > b {
		a, b = b, a
	}
	return pairKey{lo: a, hi: b}
}

// PairHash maps an unordered vertex pair to an integer id.
// Keys are stored with the smaller vertex first.
type PairHash struct {
	entries map[pairKey]int
}

// NewPairHash returns an empty pair map. The map grows past capacity.
func NewPairHash(capacity int) *PairHash {
	if capacity < 0 {
		capacity = 0
	}
	return &PairHash{entries: make(map[pairKey]int, capacity)}
}

// Get returns the id stored for the unordered pair (a, b).
func (h *PairHash) Get(a, b int) (id int, ok bool) {
	if h == nil || h.entries == nil {
		return 0, false
	}
	id, ok = h.entries[canonPair(a, b)]
	return id, ok
}

// Set inserts or replaces the id for the unordered pair (a, b).
func (h *PairHash) Set(a, b, id int) {
	if h.entries == nil {
		h.entries = make(map[pairKey]int)
	}
	h.entries[canonPair(a, b)] = id
}

// MaxInt returns the maximum value in a, or 0 when a is empty.
func MaxInt(a []int) int {
	if len(a) == 0 {
		return 0
	}
	m := a[0]
	for _, v := range a[1:] {
		if v > m {
			m = v
		}
	}
	return m
}

// UniqueSorted returns a new ascending slice with duplicates removed.
// a is not modified.
func UniqueSorted(a []int) []int {
	if len(a) == 0 {
		return []int{}
	}
	b := make([]int, len(a))
	copy(b, a)
	sort.Ints(b)
	w := 1
	for i := 1; i < len(b); i++ {
		if b[i] != b[w-1] {
			b[w] = b[i]
			w++
		}
	}
	out := make([]int, w)
	copy(out, b[:w])
	return out
}
