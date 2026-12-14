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

// Package general holds CSR tables and small integer maps used by the mesh
// and degree-of-freedom code. Signatures are fixed by docs/ARCHITECTURE.md.
package general

import "fmt"

// Ready is true once this package implements the contract.
var Ready bool

// Table is a CSR connectivity table.
type Table struct {
	I []int
	J []int
}

// NewTable returns an empty table.
func NewTable() *Table { return &Table{} }

func (t *Table) Size() int {
	if len(t.I) == 0 {
		return 0
	}
	return len(t.I) - 1
}

func (t *Table) RowSize(i int) int {
	return t.I[i+1] - t.I[i]
}

func (t *Table) Row(i int) []int {
	return t.J[t.I[i]:t.I[i+1]]
}

func (t *Table) MakeI(nrows int) {
	stub("Table.MakeI")
}

func (t *Table) AddAColumnInRow(r int) {
	stub("Table.AddAColumnInRow")
}

func (t *Table) AddColumnsInRow(r, ncol int) {
	stub("Table.AddColumnsInRow")
}

func (t *Table) MakeJ() {
	stub("Table.MakeJ")
}

func (t *Table) AddConnection(r, c int) {
	stub("Table.AddConnection")
}

func (t *Table) ShiftUpI() {
	stub("Table.ShiftUpI")
}

func (t *Table) Finalize() {
	stub("Table.Finalize")
}

func (t *Table) SortRows() {
	stub("Table.SortRows")
}

// MakeFromPairs builds a finalized table. rows[k] connects to cols[k].
func MakeFromPairs(nrows int, rows, cols []int) *Table {
	stub("MakeFromPairs")
	return nil
}

// PairHash maps an unordered vertex pair to an integer id.
type PairHash struct{}

// NewPairHash returns an empty pair map.
func NewPairHash(capacity int) *PairHash { return &PairHash{} }

func (h *PairHash) Get(a, b int) (int, bool) {
	stub("PairHash.Get")
	return 0, false
}

func (h *PairHash) Set(a, b, id int) {
	stub("PairHash.Set")
}

// MaxInt returns the maximum value, or 0 when a is empty.
func MaxInt(a []int) int {
	stub("MaxInt")
	return 0
}

// UniqueSorted returns a new sorted slice with duplicates removed.
func UniqueSorted(a []int) []int {
	stub("UniqueSorted")
	return nil
}

func stub(name string) {
	if Ready {
		return
	}
	panic(fmt.Sprintf("goport/general: %s is still a contract stub", name))
}
