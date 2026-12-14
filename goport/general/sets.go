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

import "slices"

// IntegerSet is a set of integers stored in a slice.
// Recreate sorts the values and drops duplicates, matching IntegerSet::Recreate.
// Sort only orders the current elements. Unique drops consecutive duplicates,
// so it matches Array::Unique and is meaningful after Sort.
type IntegerSet struct {
	Data []int
}

// Recreate replaces the set with a sorted copy of p, duplicates removed.
// p is not modified. An empty input yields an empty set.
func (s *IntegerSet) Recreate(p []int) {
	s.Data = UniqueSorted(p)
}

// Sort orders Data ascending. Duplicate values are kept.
func (s *IntegerSet) Sort() {
	if len(s.Data) < 2 {
		return
	}
	slices.Sort(s.Data)
}

// Unique removes consecutive duplicate values. Call it after Sort.
func (s *IntegerSet) Unique() {
	if len(s.Data) < 2 {
		return
	}
	w := 1
	for i := 1; i < len(s.Data); i++ {
		if s.Data[i] != s.Data[w-1] {
			s.Data[w] = s.Data[i]
			w++
		}
	}
	s.Data = s.Data[:w]
}

// Len returns the number of stored integers.
func (s IntegerSet) Len() int { return len(s.Data) }

// Equal reports whether the two sets contain the same sequence.
// Empty and nil data compare equal.
func (s IntegerSet) Equal(o IntegerSet) bool {
	if len(s.Data) == 0 && len(o.Data) == 0 {
		return true
	}
	return slices.Equal(s.Data, o.Data)
}

// PickElement returns the first stored integer, which is the lowest element
// after Recreate or Sort. An empty set returns an error.
func (s IntegerSet) PickElement() (int, error) {
	if len(s.Data) == 0 {
		return 0, Errorf("IntegerSet.PickElement: empty set")
	}
	return s.Data[0], nil
}

func (s IntegerSet) clone() IntegerSet {
	if len(s.Data) == 0 {
		return IntegerSet{}
	}
	d := make([]int, len(s.Data))
	copy(d, s.Data)
	return IntegerSet{Data: d}
}

// ListOfIntegerSets is an ordered list of integer sets. Insert appends a set
// that is not already present. Lookup returns an error when the set is absent;
// the C++ method aborts in that case.
type ListOfIntegerSets struct {
	list []IntegerSet
}

// Size returns the number of sets in the list.
func (l *ListOfIntegerSets) Size() int {
	if l == nil {
		return 0
	}
	return len(l.list)
}

// Insert returns the index of s. If s is not already in the list, a copy is
// appended. Comparison uses the stored sequence, so callers that want set
// equality should Recreate first, as the mesh code does.
func (l *ListOfIntegerSets) Insert(s IntegerSet) int {
	for i, cur := range l.list {
		if cur.Equal(s) {
			return i
		}
	}
	l.list = append(l.list, s.clone())
	return len(l.list) - 1
}

// Lookup returns the index of s, or an error if it is not in the list.
func (l *ListOfIntegerSets) Lookup(s IntegerSet) (int, error) {
	for i, cur := range l.list {
		if cur.Equal(s) {
			return i, nil
		}
	}
	return -1, Errorf("ListOfIntegerSets::Lookup (), integer set not found.")
}

// PickElementInSet returns the first element of set i.
func (l *ListOfIntegerSets) PickElementInSet(i int) (int, error) {
	if l == nil || i < 0 || i >= len(l.list) {
		return 0, Errorf("integer set index %d out of range", i)
	}
	return l.list[i].PickElement()
}

// AsTable writes each set as one row of a finished CSR table.
func (l *ListOfIntegerSets) AsTable() *Table {
	n := 0
	if l != nil {
		n = len(l.list)
	}
	t := NewTable()
	t.MakeI(n)
	for i := 0; i < n; i++ {
		t.AddColumnsInRow(i, len(l.list[i].Data))
	}
	t.MakeJ()
	for i := 0; i < n; i++ {
		for _, c := range l.list[i].Data {
			t.AddConnection(i, c)
		}
	}
	t.ShiftUpI()
	return t
}

// Union returns the sorted unique integers that appear in a or b.
// a and b are not modified and need not be sorted.
func Union(a, b []int) []int {
	aa := UniqueSorted(a)
	bb := UniqueSorted(b)
	out := make([]int, 0, len(aa)+len(bb))
	i, j := 0, 0
	for i < len(aa) && j < len(bb) {
		if aa[i] < bb[j] {
			out = append(out, aa[i])
			i++
		} else if bb[j] < aa[i] {
			out = append(out, bb[j])
			j++
		} else {
			out = append(out, aa[i])
			i++
			j++
		}
	}
	out = append(out, aa[i:]...)
	out = append(out, bb[j:]...)
	return out
}

// Intersect returns the sorted unique integers that appear in both a and b.
// a and b are not modified and need not be sorted.
func Intersect(a, b []int) []int {
	aa := UniqueSorted(a)
	bb := UniqueSorted(b)
	out := make([]int, 0)
	i, j := 0, 0
	for i < len(aa) && j < len(bb) {
		if aa[i] < bb[j] {
			i++
		} else if bb[j] < aa[i] {
			j++
		} else {
			out = append(out, aa[i])
			i++
			j++
		}
	}
	return out
}
