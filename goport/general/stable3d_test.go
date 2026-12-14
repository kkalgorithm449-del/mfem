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

func TestStable3DOrientation(t *testing.T) {
	// Reference tetrahedron from docs/ARCHITECTURE.md.
	// det(b-a, c-a, d-a) = 1.
	a := [3]float64{0, 0, 0}
	b := [3]float64{1, 0, 0}
	c := [3]float64{0, 1, 0}
	d := [3]float64{0, 0, 1}
	pos := Stable3D(a, b, c, d)
	if pos != 1 {
		t.Fatalf("positive orientation = %v, want 1", pos)
	}

	// Swapping the first two vertices is the fix CheckElementOrientation
	// applies, and it flips the sign.
	neg := Stable3D(b, a, c, d)
	if neg != -1 {
		t.Fatalf("negative orientation = %v, want -1", neg)
	}

	// Same predicate away from the origin.
	pos2 := Stable3D(
		[3]float64{1, 1, 1},
		[3]float64{2, 1, 1},
		[3]float64{1, 2, 1},
		[3]float64{1, 1, 2},
	)
	if pos2 != 1 {
		t.Fatalf("shifted positive = %v, want 1", pos2)
	}
	neg2 := Stable3D(
		[3]float64{1, 1, 1},
		[3]float64{1, 2, 1},
		[3]float64{2, 1, 1},
		[3]float64{1, 1, 2},
	)
	if neg2 != -1 {
		t.Fatalf("shifted negative = %v, want -1", neg2)
	}
}

func TestSTable3DTriplets(t *testing.T) {
	tab := NewSTable3D(5)
	perms := [][3]int{
		{0, 1, 2},
		{2, 1, 0},
		{1, 2, 0},
		{2, 0, 1},
		{0, 2, 1},
		{1, 0, 2},
	}
	for _, p := range perms {
		if n := tab.Push(p[0], p[1], p[2]); n != 0 {
			t.Fatalf("Push%v = %d, want 0", p, n)
		}
	}
	if tab.NumberOfElements() != 1 {
		t.Fatalf("elements = %d, want 1", tab.NumberOfElements())
	}
	if n := tab.Push(0, 1, 3); n != 1 {
		t.Fatalf("second triplet = %d, want 1", n)
	}
	if tab.Index(3, 0, 1) != 1 || tab.Index(0, 1, 4) != -1 {
		t.Fatal("Index mismatch")
	}
	if _, err := tab.Get(0, 1, 4); err == nil {
		t.Fatal("missing Get returned nil error")
	}
	got, err := tab.Get(1, 3, 0)
	if err != nil || got != 1 {
		t.Fatalf("Get = %d, %v", got, err)
	}
	if tab.Push(1, 1, 2) != -1 {
		t.Fatal("diagonal Push did not return -1")
	}

	// Push4 drops the largest index. (0,1,2,9) is the face (0,1,2).
	if n := tab.Push4(9, 2, 0, 1); n != 0 {
		t.Fatalf("Push4 = %d, want 0", n)
	}
	if tab.Index4(4, 3, 1, 0) != 1 {
		t.Fatal("Index4 missed the stored face")
	}
	if tab.Push4(1, 1, 2, 3) != -1 {
		t.Fatal("repeated Push4 did not return -1")
	}
	if tab.NumberOfElements() != 2 {
		t.Fatalf("elements = %d, want 2", tab.NumberOfElements())
	}
}
