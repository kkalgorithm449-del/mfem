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
	"reflect"
	"testing"
)

// Coordinates transcribed from NCMesh::GridSfcOrdering2D / GridSfcOrdering3D.
// The sizes cover the long split, the odd-half adjustment, and each choice of
// major axis in the 3D entry point.
func TestGridSfcOrderingCurves(t *testing.T) {
	twoD := []struct {
		w, h int
		want []int
	}{
		{2, 2, []int{0, 0, 0, 1, 1, 1, 1, 0}},
		{2, 3, []int{0, 0, 1, 0, 1, 1, 1, 2, 0, 2, 0, 1}},
		{4, 3, []int{0, 0, 1, 0, 1, 1, 0, 1, 0, 2, 1, 2, 2, 2, 3, 2, 3, 1, 2, 1, 2, 0, 3, 0}},
		{4, 4, []int{0, 0, 1, 0, 1, 1, 0, 1, 0, 2, 0, 3, 1, 3, 1, 2, 2, 2, 2, 3, 3, 3, 3, 2, 3, 1, 2, 1, 2, 0, 3, 0}},
		{5, 3, []int{0, 0, 0, 1, 0, 2, 1, 2, 1, 1, 1, 0, 2, 0, 2, 1, 2, 2, 3, 2, 4, 2, 4, 1, 3, 1, 3, 0, 4, 0}},
		{7, 2, []int{0, 0, 0, 1, 1, 1, 1, 0, 2, 0, 2, 1, 3, 1, 3, 0, 4, 0, 4, 1, 5, 1, 6, 1, 6, 0, 5, 0}},
	}
	for _, tc := range twoD {
		got := gridSfcOrdering2D(tc.w, tc.h)
		if !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("2D %dx%d got %v want %v", tc.w, tc.h, got, tc.want)
		}
	}

	threeD := []struct {
		w, h, d int
		want    []int
	}{
		{2, 2, 2, []int{0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0}},
		{1, 3, 1, []int{0, 0, 0, 0, 1, 0, 0, 2, 0}},
		{1, 1, 3, []int{0, 0, 0, 0, 0, 1, 0, 0, 2}},
		{4, 2, 1, []int{0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 2, 0, 0, 2, 1, 0, 3, 1, 0, 3, 0, 0}},
		{3, 3, 2, []int{
			0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0,
			0, 2, 0, 1, 2, 0, 0, 2, 1, 1, 2, 1, 2, 2, 1, 2, 2, 0, 2, 1, 0, 2, 1, 1, 2, 0, 1, 2, 0, 0,
		}},
		{4, 2, 4, []int{
			0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1,
			0, 0, 2, 0, 1, 2, 0, 1, 3, 0, 0, 3, 1, 0, 3, 1, 1, 3, 1, 1, 2, 1, 0, 2,
			2, 0, 2, 2, 1, 2, 2, 1, 3, 2, 0, 3, 3, 0, 3, 3, 1, 3, 3, 1, 2, 3, 0, 2,
			3, 0, 1, 2, 0, 1, 2, 1, 1, 3, 1, 1, 3, 1, 0, 2, 1, 0, 2, 0, 0, 3, 0, 0,
		}},
	}
	for _, tc := range threeD {
		got := gridSfcOrdering3D(tc.w, tc.h, tc.d)
		if !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("3D %dx%dx%d got %v want %v", tc.w, tc.h, tc.d, got, tc.want)
		}
	}
}

func TestGridSfcVisitsEachCellOnce(t *testing.T) {
	for w := 1; w <= 6; w++ {
		for h := 1; h <= 6; h++ {
			coords := gridSfcOrdering2D(w, h)
			if len(coords) != 2*w*h {
				t.Fatalf("2D %dx%d len %d", w, h, len(coords))
			}
			seen := make([]bool, w*h)
			for i := 0; i < len(coords); i += 2 {
				x, y := coords[i], coords[i+1]
				if x < 0 || x >= w || y < 0 || y >= h || seen[x+y*w] {
					t.Fatalf("2D %dx%d bad cell (%d,%d) at %d", w, h, x, y, i/2)
				}
				seen[x+y*w] = true
			}
		}
	}
	for w := 1; w <= 4; w++ {
		for h := 1; h <= 4; h++ {
			for d := 1; d <= 4; d++ {
				coords := gridSfcOrdering3D(w, h, d)
				if len(coords) != 3*w*h*d {
					t.Fatalf("3D %dx%dx%d len %d", w, h, d, len(coords))
				}
				seen := make([]bool, w*h*d)
				for i := 0; i < len(coords); i += 3 {
					x, y, z := coords[i], coords[i+1], coords[i+2]
					id := x + (y+z*h)*w
					if x < 0 || x >= w || y < 0 || y >= h || z < 0 || z >= d || seen[id] {
						t.Fatalf("3D %dx%dx%d bad cell (%d,%d,%d)", w, h, d, x, y, z)
					}
					seen[id] = true
				}
			}
		}
	}
}
