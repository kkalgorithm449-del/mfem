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

import "testing"

func TestIntegerSetSortAndList(t *testing.T) {
	in := []int{3, 1, 3, 2, 1}
	orig := append([]int(nil), in...)
	var s IntegerSet
	s.Recreate(in)
	mustInts(t, in, orig)
	mustInts(t, s.Data, []int{1, 2, 3})
	if s.Len() != 3 {
		t.Fatalf("Len = %d", s.Len())
	}
	got, err := s.PickElement()
	if err != nil || got != 1 {
		t.Fatalf("PickElement = %d, %v", got, err)
	}

	unsorted := IntegerSet{Data: []int{3, 1, 3}}
	unsorted.Sort()
	mustInts(t, unsorted.Data, []int{1, 3, 3})
	unsorted.Unique()
	mustInts(t, unsorted.Data, []int{1, 3})

	// Unique only drops consecutive duplicates, matching std::unique.
	consec := IntegerSet{Data: []int{1, 2, 1}}
	consec.Unique()
	mustInts(t, consec.Data, []int{1, 2, 1})

	var empty IntegerSet
	if _, err := empty.PickElement(); err == nil {
		t.Fatal("empty PickElement returned nil error")
	}
	empty.Recreate(nil)
	if empty.Len() != 0 || !empty.Equal(IntegerSet{}) {
		t.Fatalf("empty recreate: %#v", empty)
	}

	var list ListOfIntegerSets
	a := IntegerSet{}
	a.Recreate([]int{4, 1, 4})
	b := IntegerSet{}
	b.Recreate([]int{1, 4})
	c := IntegerSet{}
	c.Recreate([]int{2})
	if list.Insert(a) != 0 || list.Insert(b) != 0 {
		t.Fatal("equal sets did not share an index")
	}
	if list.Insert(c) != 1 || list.Size() != 2 {
		t.Fatalf("size = %d", list.Size())
	}
	// Mutating the caller's set must not change the stored copy.
	a.Data[0] = 9
	id, err := list.Lookup(b)
	if err != nil || id != 0 {
		t.Fatalf("Lookup = %d, %v", id, err)
	}
	if _, err := list.Lookup(IntegerSet{Data: []int{7}}); err == nil {
		t.Fatal("missing Lookup returned nil error")
	}
	el, err := list.PickElementInSet(0)
	if err != nil || el != 1 {
		t.Fatalf("PickElementInSet = %d, %v", el, err)
	}
	tab := list.AsTable()
	mustInts(t, tab.I, []int{0, 2, 3})
	mustInts(t, tab.Row(0), []int{1, 4})
	mustInts(t, tab.Row(1), []int{2})
}

func TestUnionAndIntersect(t *testing.T) {
	a := []int{3, 1, 3, 2}
	b := []int{4, 2, 2, 0}
	aCopy := append([]int(nil), a...)
	bCopy := append([]int(nil), b...)

	mustInts(t, Union(a, b), []int{0, 1, 2, 3, 4})
	mustInts(t, Intersect(a, b), []int{2})
	mustInts(t, a, aCopy)
	mustInts(t, b, bCopy)

	mustInts(t, Union(nil, nil), []int{})
	mustInts(t, Intersect(nil, []int{1, 1}), []int{})
	mustInts(t, Intersect([]int{5, 1, 5}, []int{1, 9, 5, 1}), []int{1, 5})
	mustInts(t, Union([]int{8}, []int{8, 8}), []int{8})

	// Disjoint and nested.
	mustInts(t, Intersect([]int{1, 2}, []int{3, 4}), []int{})
	mustInts(t, Union([]int{1, 2}, []int{}), []int{1, 2})
	mustInts(t, Intersect([]int{1, 2, 3}, []int{2}), []int{2})
}
