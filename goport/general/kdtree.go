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
	"math"
	"sort"
)

// KDPoint is a point in 3D. KDTree uses the L2 norm from KDTreeNorms::Norm_l2.
type KDPoint [3]float64

type kdNode struct {
	pt  KDPoint
	ind int
}

type kdBest struct {
	dist  float64
	pos   int
	level int
	sp    KDPoint
}

// KDTree is a 3D k-d tree. Add points, call Sort (or let FindClosestPoint sort),
// then query the nearest neighbor. The split and search follow KDTree::SortInPlace
// and KDTree::PSearch in general/kdtree.hpp. Distance is the Euclidean norm.
type KDTree struct {
	nodes  []kdNode
	sorted bool
}

// AddPoint appends a point and its index. The tree is unsorted until Sort.
func (t *KDTree) AddPoint(p KDPoint, index int) {
	t.nodes = append(t.nodes, kdNode{pt: p, ind: index})
	t.sorted = false
}

// Len returns the number of points.
func (t *KDTree) Len() int {
	if t == nil {
		return 0
	}
	return len(t.nodes)
}

// Sort builds the tree in place. Call it again after further inserts.
func (t *KDTree) Sort() {
	sortKD(t.nodes, 0)
	t.sorted = true
}

// FindClosestPoint returns the index of the nearest stored point and the
// Euclidean distance to it. An empty tree returns an error.
func (t *KDTree) FindClosestPoint(p KDPoint) (index int, dist float64, err error) {
	if t == nil || len(t.nodes) == 0 {
		return 0, 0, Errorf("KDTree: no points")
	}
	if !t.sorted {
		t.Sort()
	}
	bc := kdBest{
		dist: kdDist(t.nodes[0].pt, p),
		pos:  0,
		sp:   p,
	}
	t.psearch(0, len(t.nodes), 0, &bc)
	return t.nodes[bc.pos].ind, bc.dist, nil
}

func kdDist(a, b KDPoint) float64 {
	dx := a[0] - b[0]
	dy := a[1] - b[1]
	dz := a[2] - b[2]
	return math.Sqrt(dx*dx + dy*dy + dz*dz)
}

func sortKD(nodes []kdNode, level int) {
	siz := len(nodes)
	if siz <= 2 {
		return
	}
	dim := level % 3
	sort.Slice(nodes, func(i, j int) bool {
		return nodes[i].pt[dim] < nodes[j].pt[dim]
	})
	mid := siz / 2
	sortKD(nodes[:mid], level+1)
	sortKD(nodes[mid+1:], level+1)
}

// psearch follows KDTree::PSearch. Ranges are half-open [begin, end).
func (t *KDTree) psearch(begin, end, level int, bc *kdBest) {
	dim := level % 3
	siz := end - begin
	mid := begin + siz/2
	if siz > 2 {
		level++
		med := t.nodes[mid].pt[dim]
		if bc.sp[dim]-bc.dist > med {
			t.psearch(mid+1, end, level, bc)
		} else if bc.sp[dim]+bc.dist < med {
			t.psearch(begin, mid, level, bc)
		} else if bc.sp[dim] < med {
			t.psearch(begin, mid, level, bc)
			if !(bc.sp[dim]+bc.dist < med) {
				t.psearch(mid+1, end, level, bc)
				t.consider(mid, level, bc)
			}
		} else {
			t.psearch(mid+1, end, level, bc)
			if !(bc.sp[dim]-bc.dist > med) {
				t.psearch(begin, mid, level, bc)
				t.consider(mid, level, bc)
			}
		}
		return
	}
	for i := begin; i < end; i++ {
		t.consider(i, level, bc)
	}
}

func (t *KDTree) consider(i, level int, bc *kdBest) {
	dd := kdDist(t.nodes[i].pt, bc.sp)
	if dd < bc.dist {
		bc.pos = i
		bc.dist = dd
		bc.level = level
	}
}
