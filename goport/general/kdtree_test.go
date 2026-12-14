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
	"testing"
)

func TestKDTreeNearest(t *testing.T) {
	var tree KDTree
	if _, _, err := tree.FindClosestPoint(KDPoint{}); err == nil {
		t.Fatal("empty tree returned nil error")
	}

	pts := []KDPoint{
		{0, 0, 0},
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
		{5, 5, 5},
		{5, 5, 6},
		{2, -1, 0.5},
		{-3, 4, 1},
	}
	for i, p := range pts {
		tree.AddPoint(p, 100+i)
	}
	tree.Sort()
	if tree.Len() != len(pts) {
		t.Fatalf("Len = %d", tree.Len())
	}

	queries := []KDPoint{
		{0.1, 0.1, 0.05},
		{0.9, 0.05, -0.1},
		{5.1, 5.0, 5.8},
		{2.2, -0.8, 0.4},
		{-2.5, 3.5, 0.7},
		{10, 10, 10},
	}
	for _, q := range queries {
		wantI, wantD := bruteClosest(pts, q)
		got, dist, err := tree.FindClosestPoint(q)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(dist-wantD) > 1e-12 {
			t.Fatalf("query %v dist %v, want %v", q, dist, wantD)
		}
		if kdDist(pts[got-100], q) > wantD+1e-12 {
			t.Fatalf("query %v index %d is not a nearest point", q, got)
		}
		if got != 100+wantI && math.Abs(kdDist(pts[got-100], q)-wantD) > 1e-12 {
			t.Fatalf("query %v index %d, want %d", q, got, 100+wantI)
		}
	}

	// A point inserted after Sort is visible on the next query.
	tree.AddPoint(KDPoint{20, 20, 20}, 7)
	got, dist, err := tree.FindClosestPoint(KDPoint{19, 20, 21})
	if err != nil {
		t.Fatal(err)
	}
	if got != 7 || math.Abs(dist-math.Sqrt(2)) > 1e-12 {
		t.Fatalf("new point: index %d dist %v", got, dist)
	}
}

func TestKDTreeMatchesBruteForce(t *testing.T) {
	var tree KDTree
	pts := make([]KDPoint, 40)
	x := uint64(1)
	next := func() float64 {
		x = x*6364136223846793005 + 1
		return float64(int64(x%2001)-1000) / 10
	}
	for i := range pts {
		pts[i] = KDPoint{next(), next(), next()}
		tree.AddPoint(pts[i], i)
	}
	for q := 0; q < 25; q++ {
		query := KDPoint{next(), next(), next()}
		_, wantD := bruteClosest(pts, query)
		got, dist, err := tree.FindClosestPoint(query)
		if err != nil {
			t.Fatal(err)
		}
		if got < 0 || got >= len(pts) {
			t.Fatalf("index %d", got)
		}
		if math.Abs(dist-wantD) > 1e-9 || math.Abs(kdDist(pts[got], query)-wantD) > 1e-9 {
			t.Fatalf("query %v: index %d dist %v, brute %v", query, got, dist, wantD)
		}
	}
}

func bruteClosest(pts []KDPoint, q KDPoint) (int, float64) {
	bestI := 0
	bestD := kdDist(pts[0], q)
	for i := 1; i < len(pts); i++ {
		d := kdDist(pts[i], q)
		if d < bestD {
			bestD = d
			bestI = i
		}
	}
	return bestI, bestD
}
