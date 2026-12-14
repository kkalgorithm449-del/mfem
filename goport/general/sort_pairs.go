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
	"cmp"
	"sort"
)

// Pair is an ordered pair. Ordering and equality use One only, matching
// operator< and operator== in general/sort_pairs.hpp.
type Pair[A, B any] struct {
	One A
	Two B
}

// PairEqual reports whether the first elements are equal.
func PairEqual[A comparable, B any](p, q Pair[A, B]) bool {
	return p.One == q.One
}

// SortPairs sorts pairs by the first element, in place.
func SortPairs[A cmp.Ordered, B any](pairs []Pair[A, B]) {
	sort.Slice(pairs, func(i, j int) bool {
		return pairs[i].One < pairs[j].One
	})
}

// Triple is an ordered triple. Ordering is lexicographic on all three fields,
// matching operator< in general/sort_pairs.hpp.
type Triple[A, B, C any] struct {
	One   A
	Two   B
	Three C
}

// SortTriples sorts triples lexicographically, in place.
func SortTriples[A, B, C cmp.Ordered](triples []Triple[A, B, C]) {
	sort.Slice(triples, func(i, j int) bool {
		return lessTriple(triples[i], triples[j])
	})
}

func lessTriple[A, B, C cmp.Ordered](p, q Triple[A, B, C]) bool {
	if p.One != q.One {
		return p.One < q.One
	}
	if p.Two != q.Two {
		return p.Two < q.Two
	}
	return p.Three < q.Three
}
