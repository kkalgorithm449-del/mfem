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

package general

import (
	"slices"
	"testing"
)

func mustInts(t *testing.T, got, want []int) {
	t.Helper()
	if !slices.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestReady(t *testing.T) {
	if !Ready {
		t.Fatal("Ready is false")
	}
}

func TestBuildProtocolOutOfOrder(t *testing.T) {
	tab := NewTable()
	if tab.Size() != 0 {
		t.Fatalf("empty Size() = %d, want 0", tab.Size())
	}

	const nrows = 4
	tab.MakeI(nrows)
	if tab.Size() != nrows {
		t.Fatalf("Size() = %d, want %d", tab.Size(), nrows)
	}
	if len(tab.I) != nrows+1 {
		t.Fatalf("len(I) = %d, want %d", len(tab.I), nrows+1)
	}
	for i, v := range tab.I {
		if v != 0 {
			t.Fatalf("I[%d] = %d, want 0", i, v)
		}
	}

	// Row counts: 2, 0, 3, 1. Row 0 uses both increment helpers.
	tab.AddAColumnInRow(0)
	if tab.I[0] != 1 {
		t.Fatalf("after AddAColumnInRow, I[0] = %d", tab.I[0])
	}
	tab.AddColumnsInRow(0, 1)
	tab.AddColumnsInRow(1, 0)
	tab.AddColumnsInRow(2, 3)
	tab.AddAColumnInRow(3)
	mustInts(t, tab.I, []int{2, 0, 3, 1, 0})

	tab.MakeJ()
	mustInts(t, tab.I, []int{0, 2, 2, 5, 6})
	if len(tab.J) != 6 {
		t.Fatalf("len(J) = %d, want 6", len(tab.J))
	}

	// Fill row 2 before row 0, and interleave the other rows.
	tab.AddConnection(2, 9)
	if tab.J[2] != 9 || tab.I[2] != 3 {
		t.Fatalf("out-of-order first write: I %v J %v", tab.I, tab.J)
	}
	tab.AddConnection(0, 4)
	tab.AddConnection(2, 1)
	tab.AddConnection(3, 7)
	tab.AddConnection(0, 8)
	tab.AddConnection(2, 9)
	mustInts(t, tab.I, []int{2, 2, 5, 6, 6})
	mustInts(t, tab.J, []int{4, 8, 9, 1, 9, 7})

	tab.ShiftUpI()
	if tab.I[0] != 0 {
		t.Fatalf("I[0] = %d, want 0", tab.I[0])
	}
	mustInts(t, tab.I, []int{0, 2, 2, 5, 6})
	if tab.RowSize(0) != 2 || tab.RowSize(1) != 0 || tab.RowSize(2) != 3 || tab.RowSize(3) != 1 {
		t.Fatalf("row sizes %d %d %d %d", tab.RowSize(0), tab.RowSize(1), tab.RowSize(2), tab.RowSize(3))
	}
	// ShiftUpI keeps insertion order, including the duplicate 9.
	mustInts(t, tab.Row(0), []int{4, 8})
	mustInts(t, tab.Row(1), []int{})
	mustInts(t, tab.Row(2), []int{9, 1, 9})
	mustInts(t, tab.Row(3), []int{7})

	row := tab.Row(2)
	if &row[0] != &tab.J[tab.I[2]] {
		t.Fatal("Row does not alias J")
	}
	row[0] = 42
	if tab.J[tab.I[2]] != 42 {
		t.Fatal("mutating Row did not mutate J")
	}
}

func TestEmptyBuild(t *testing.T) {
	tab := NewTable()
	tab.MakeI(0)
	if tab.Size() != 0 || len(tab.I) != 1 || tab.I[0] != 0 {
		t.Fatalf("MakeI(0): size %d I %v", tab.Size(), tab.I)
	}
	tab.MakeJ()
	tab.ShiftUpI()
	tab.Finalize()
	tab.SortRows()
	if len(tab.J) != 0 || len(tab.I) != 1 || tab.I[0] != 0 {
		t.Fatalf("empty build: I %v J %v", tab.I, tab.J)
	}
}

func TestFinalizeRemovesNegativeOne(t *testing.T) {
	tab := NewTable()
	tab.MakeI(2)
	tab.AddColumnsInRow(0, 4)
	tab.AddColumnsInRow(1, 3)
	tab.MakeJ()
	// row 0: 3, -1, 1, -1    row 1: -1, 4, 2
	for _, c := range []int{3, -1, 1, -1} {
		tab.AddConnection(0, c)
	}
	for _, c := range []int{-1, 4, 2} {
		tab.AddConnection(1, c)
	}
	tab.ShiftUpI()
	mustInts(t, tab.J, []int{3, -1, 1, -1, -1, 4, 2})

	tab.Finalize()
	mustInts(t, tab.I, []int{0, 2, 4})
	mustInts(t, tab.J, []int{3, 1, 4, 2})
	mustInts(t, tab.Row(0), []int{3, 1})
	mustInts(t, tab.Row(1), []int{4, 2})
	if len(tab.J) != tab.I[tab.Size()] {
		t.Fatalf("len(J) = %d, I[nrows] = %d", len(tab.J), tab.I[tab.Size()])
	}

	// Idempotent, and the second call does not rebuild J.
	jptr := &tab.J[0]
	tab.Finalize()
	if &tab.J[0] != jptr {
		t.Fatal("Finalize reallocated J when no entry was -1")
	}
	mustInts(t, tab.I, []int{0, 2, 4})
	mustInts(t, tab.Row(0), []int{3, 1})
	mustInts(t, tab.Row(1), []int{4, 2})

	// A table that never contained -1 is left in place.
	clean := NewTable()
	clean.MakeI(1)
	clean.AddColumnsInRow(0, 2)
	clean.MakeJ()
	clean.AddConnection(0, 6)
	clean.AddConnection(0, 5)
	clean.ShiftUpI()
	before := &clean.J[0]
	iBefore := append([]int(nil), clean.I...)
	jBefore := append([]int(nil), clean.J...)
	clean.Finalize()
	if &clean.J[0] != before {
		t.Fatal("Finalize reallocated a table with no -1")
	}
	mustInts(t, clean.I, iBefore)
	mustInts(t, clean.J, jBefore)
	mustInts(t, clean.Row(0), []int{6, 5})
}

func TestSortRowsKeepsDuplicates(t *testing.T) {
	tab := NewTable()
	tab.MakeI(3)
	tab.AddColumnsInRow(0, 3)
	tab.AddColumnsInRow(2, 2)
	tab.MakeJ()
	for _, c := range []int{4, 1, 4} {
		tab.AddConnection(0, c)
	}
	tab.AddConnection(2, 0)
	tab.AddConnection(2, -2)
	tab.ShiftUpI()

	tab.SortRows()
	mustInts(t, tab.Row(0), []int{1, 4, 4})
	mustInts(t, tab.Row(1), []int{})
	mustInts(t, tab.Row(2), []int{-2, 0})
	mustInts(t, tab.J, []int{1, 4, 4, -2, 0})
}

func TestMakeFromPairsDedup(t *testing.T) {
	rows := []int{2, 0, 2, 0, 1, 0, 2}
	cols := []int{5, 3, 5, 1, 4, 3, 1}
	rowsCopy := append([]int(nil), rows...)
	colsCopy := append([]int(nil), cols...)

	tab := MakeFromPairs(4, rows, cols)
	mustInts(t, rows, rowsCopy)
	mustInts(t, cols, colsCopy)
	if tab.Size() != 4 {
		t.Fatalf("Size() = %d, want 4", tab.Size())
	}
	mustInts(t, tab.I, []int{0, 2, 3, 5, 5})
	mustInts(t, tab.Row(0), []int{1, 3})
	mustInts(t, tab.Row(1), []int{4})
	mustInts(t, tab.Row(2), []int{1, 5})
	if tab.RowSize(3) != 0 {
		t.Fatalf("row 3 size = %d, want 0", tab.RowSize(3))
	}

	// Already sorted and unique, so Finalize and SortRows change nothing.
	jptr := &tab.J[0]
	tab.Finalize()
	tab.SortRows()
	if &tab.J[0] != jptr {
		t.Fatal("post-process reallocated MakeFromPairs table")
	}
	mustInts(t, tab.Row(0), []int{1, 3})

	one := MakeFromPairs(1, []int{0, 0, 0}, []int{8, 8, 8})
	mustInts(t, one.Row(0), []int{8})

	neg := MakeFromPairs(1, []int{0, 0, 0, 0}, []int{2, -1, 2, 0})
	mustInts(t, neg.Row(0), []int{-1, 0, 2})

	empty := MakeFromPairs(0, nil, nil)
	if empty.Size() != 0 || len(empty.I) != 1 || empty.I[0] != 0 || len(empty.J) != 0 {
		t.Fatalf("empty pairs: size %d I %v J %v", empty.Size(), empty.I, empty.J)
	}
}

func TestPairHashGrowthAndOrder(t *testing.T) {
	h := NewPairHash(1)
	const n = 64
	for i := 0; i < n; i++ {
		// Insert with the larger vertex first.
		h.Set(i*2+1, i*2, i)
	}
	if len(h.entries) != n {
		t.Fatalf("len = %d, want %d", len(h.entries), n)
	}
	for i := 0; i < n; i++ {
		id, ok := h.Get(i*2, i*2+1)
		if !ok || id != i {
			t.Fatalf("Get(%d, %d) = (%d, %v), want (%d, true)", i*2, i*2+1, id, ok, i)
		}
		if _, ok := h.entries[pairKey{lo: i * 2, hi: i*2 + 1}]; !ok {
			t.Fatalf("pair (%d, %d) was not stored smaller-first", i*2, i*2+1)
		}
	}
	if _, ok := h.Get(0, 2); ok {
		t.Fatal("Get of a missing pair returned ok")
	}

	// (1, 5) is not among the pairs inserted above.
	h.Set(5, 1, 100)
	h.Set(1, 5, 200)
	id, ok := h.Get(5, 1)
	if !ok || id != 200 {
		t.Fatalf("replaced Get(5, 1) = (%d, %v), want (200, true)", id, ok)
	}
	id, ok = h.Get(1, 5)
	if !ok || id != 200 {
		t.Fatalf("replaced Get(1, 5) = (%d, %v), want (200, true)", id, ok)
	}
	if len(h.entries) != n+1 {
		t.Fatalf("replace changed len to %d, want %d", len(h.entries), n+1)
	}

	h.Set(4, 4, 7)
	id, ok = h.Get(4, 4)
	if !ok || id != 7 {
		t.Fatalf("Get(4, 4) = (%d, %v), want (7, true)", id, ok)
	}

	h.Set(8, -3, 11)
	id, ok = h.Get(-3, 8)
	if !ok || id != 11 {
		t.Fatalf("Get(-3, 8) = (%d, %v), want (11, true)", id, ok)
	}
	if _, ok := h.entries[pairKey{lo: -3, hi: 8}]; !ok {
		t.Fatal("negative vertex was not stored first")
	}
	if _, ok := h.entries[pairKey{lo: 8, hi: -3}]; ok {
		t.Fatal("pair stored with the larger vertex first")
	}

	h0 := NewPairHash(0)
	h0.Set(2, 1, 9)
	id, ok = h0.Get(1, 2)
	if !ok || id != 9 {
		t.Fatalf("capacity 0 Get = (%d, %v), want (9, true)", id, ok)
	}

	// A stored id of 0 is present.
	h0.Set(3, 3, 0)
	id, ok = h0.Get(3, 3)
	if !ok || id != 0 {
		t.Fatalf("Get of id 0 = (%d, %v), want (0, true)", id, ok)
	}
}

func TestMaxInt(t *testing.T) {
	if MaxInt(nil) != 0 {
		t.Fatal("nil")
	}
	if MaxInt([]int{}) != 0 {
		t.Fatal("empty")
	}
	if MaxInt([]int{0}) != 0 {
		t.Fatal("zero")
	}
	if MaxInt([]int{-5, -1, -3}) != -1 {
		t.Fatal("negatives")
	}
	if MaxInt([]int{1, 9, 3}) != 9 {
		t.Fatal("positives")
	}
	if MaxInt([]int{-2, 4, 4}) != 4 {
		t.Fatal("mixed")
	}
}

func TestUniqueSorted(t *testing.T) {
	if len(UniqueSorted(nil)) != 0 || len(UniqueSorted([]int{})) != 0 {
		t.Fatal("empty")
	}
	in := []int{3, 1, 3, 2, 1}
	orig := append([]int(nil), in...)
	mustInts(t, UniqueSorted(in), []int{1, 2, 3})
	mustInts(t, in, orig)

	mustInts(t, UniqueSorted([]int{5, 5, 5}), []int{5})
	mustInts(t, UniqueSorted([]int{-2, -2, 3, 0}), []int{-2, 0, 3})

	sorted := []int{1, 2, 3}
	got := UniqueSorted(sorted)
	got[0] = 9
	if sorted[0] != 1 {
		t.Fatal("UniqueSorted aliased its input")
	}
}
