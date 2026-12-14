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

func TestHashTableInt64(t *testing.T) {
	h := NewHashTable(3) // rounded up to 4
	if h.mask+1 != 4 {
		t.Fatalf("bins = %d, want 4", h.mask+1)
	}
	if h.Find(7) != -1 || h.Size() != 0 {
		t.Fatal("empty find")
	}

	keys := []int64{0, 1, -1, 42, 1 << 40, -1 << 33, 7, 7, 100, 101, 102}
	ids := make([]int, len(keys))
	for i, k := range keys {
		ids[i] = h.Get(k)
	}
	if ids[6] != ids[7] {
		t.Fatalf("duplicate key ids %d and %d", ids[6], ids[7])
	}
	if h.Size() != len(keys)-1 {
		t.Fatalf("Size = %d, want %d", h.Size(), len(keys)-1)
	}
	// Five live keys fit in 4 bins only after a rehash (fill factor 2).
	if h.mask+1 < 8 {
		t.Fatalf("table did not grow: bins = %d", h.mask+1)
	}
	for i, k := range keys {
		if got := h.Find(k); got != ids[i] {
			t.Fatalf("Find(%d) = %d, want %d", k, got, ids[i])
		}
		if !h.IdExists(ids[i]) {
			t.Fatalf("id %d missing", ids[i])
		}
	}
	if h.Find(999) != -1 {
		t.Fatal("missing key found")
	}

	dead := ids[2]
	if err := h.Delete(dead); err != nil {
		t.Fatal(err)
	}
	if h.Find(keys[2]) != -1 || h.IdExists(dead) {
		t.Fatal("deleted key still present")
	}
	if err := h.Delete(dead); err == nil {
		t.Fatal("second delete returned nil error")
	}
	reused := h.Get(keys[2])
	if reused != dead {
		t.Fatalf("reused id = %d, want %d", reused, dead)
	}
	if h.Find(keys[0]) != ids[0] || h.Find(keys[2]) != dead {
		t.Fatal("keys not found after reuse")
	}

	// PairHash is a different map and is not replaced by this table.
	ph := NewPairHash(1)
	ph.Set(2, 1, 5)
	if id, ok := ph.Get(1, 2); !ok || id != 5 {
		t.Fatalf("PairHash Get = %d, %v", id, ok)
	}
}
