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

package mesh

import (
	"fmt"
	"sort"

	"mfem.org/goport/general"
)

type vertKey struct {
	n int
	v [4]int
}

func makeVertKey(ids []int) (vertKey, error) {
	if len(ids) == 0 || len(ids) > 4 {
		return vertKey{}, fmt.Errorf("facet with %d vertices", len(ids))
	}
	k := vertKey{n: len(ids)}
	copy(k.v[:], ids)
	sort.Ints(k.v[:k.n])
	return k, nil
}

// ElementToElement returns elements that share a codimension-1 facet.
// Rows are sorted. In 2D a facet is an edge; in 3D it is a face.
// A boundary facet has one owner and does not appear. A facet owned by
// more than two elements is an error.
func (m *Mesh) ElementToElement() (*general.Table, error) {
	if m == nil {
		return nil, fmt.Errorf("mesh: nil mesh")
	}
	if len(m.ElemGeom) != len(m.ElemVerts) {
		return nil, fmt.Errorf("mesh: element arrays have different lengths")
	}
	groups := make(map[vertKey][]int)
	for i, g := range m.ElemGeom {
		facets, ok := facetsOf(g)
		if !ok {
			return nil, fmt.Errorf("mesh: element %d has geometry %s", i, g)
		}
		ev := m.ElemVerts[i]
		for _, local := range facets {
			ids := make([]int, len(local))
			for k, lv := range local {
				if lv < 0 || lv >= len(ev) {
					return nil, fmt.Errorf("mesh: element %d facet vertex %d", i, lv)
				}
				ids[k] = ev[lv]
			}
			key, err := makeVertKey(ids)
			if err != nil {
				return nil, fmt.Errorf("mesh: element %d: %w", i, err)
			}
			groups[key] = append(groups[key], i)
		}
	}
	var rows, cols []int
	for _, els := range groups {
		els = uniqueIDs(els)
		if len(els) <= 1 {
			continue
		}
		if len(els) > 2 {
			return nil, fmt.Errorf("mesh: face shared by %d elements", len(els))
		}
		rows = append(rows, els[0], els[1])
		cols = append(cols, els[1], els[0])
	}
	return general.MakeFromPairs(m.NE(), rows, cols), nil
}

func uniqueIDs(a []int) []int {
	if len(a) < 2 {
		return a
	}
	seen := make(map[int]struct{}, len(a))
	out := make([]int, 0, len(a))
	for _, v := range a {
		if _, ok := seen[v]; ok {
			continue
		}
		seen[v] = struct{}{}
		out = append(out, v)
	}
	return out
}
