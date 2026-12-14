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

package main

import (
	"bytes"
	"io"
	"strings"
	"testing"

	"mfem.org/goport/mesh"
)

func TestRefinementLevels(t *testing.T) {
	cases := []struct {
		ne, dim, want int
	}{
		{20, 2, 5}, // star.mesh: 20 * 4^5 = 20480 <= 50000
		{4, 2, 6},  // 4 * 4^6 = 16384, 4 * 4^7 = 65536
		{1, 2, 7},  // 4^7 = 16384, 4^8 = 65536
		{50000, 2, 0},
		{50001, 2, 0},
		{0, 2, 0},
		{4, 0, 0},
		{1, 3, 5},     // 8^5 = 32768, 8^6 = 262144
		{3125, 2, 2},  // 50000/3125 = 16 = 2^4, floor(4/2) = 2
		{12500, 2, 1}, // 50000/12500 = 4 = 2^2
	}
	for _, c := range cases {
		if got := refinementLevels(c.ne, c.dim); got != c.want {
			t.Errorf("refinementLevels(%d, %d) = %d, want %d", c.ne, c.dim, got, c.want)
		}
	}
}

func TestRefinementStaysWithinCap(t *testing.T) {
	for _, dim := range []int{2, 3} {
		factor := 1
		for d := 0; d < dim; d++ {
			factor *= 2
		}
		for ne := 1; ne <= 50000; ne += 250 {
			levels := refinementLevels(ne, dim)
			n := ne
			for l := 0; l < levels; l++ {
				if n > 50000/factor {
					t.Fatalf("NE=%d dim=%d level %d/%d would pass %d", ne, dim, l, levels, n)
				}
				n *= factor
			}
			if n > 50000 {
				t.Fatalf("NE=%d dim=%d levels=%d final=%d", ne, dim, levels, n)
			}
			if n <= 50000/factor {
				t.Fatalf("NE=%d dim=%d levels=%d can refine again from %d", ne, dim, levels, n)
			}
		}
	}
}

func TestOrderRejected(t *testing.T) {
	var stderr bytes.Buffer
	code := run([]string{"-o", "2", "-vis"}, io.Discard, &stderr)
	if code == 0 {
		t.Fatal("order 2 exited 0")
	}
	if !strings.Contains(stderr.String(), "order") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}

func TestMeshRequired(t *testing.T) {
	var stderr bytes.Buffer
	code := run([]string{"-o", "1", "-no-vis"}, io.Discard, &stderr)
	if code == 0 {
		t.Fatal("missing -m exited 0")
	}
	if !strings.Contains(stderr.String(), "-m") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}

func TestMeshReadError(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"-m", "does-not-exist.mesh", "-o", "1", "-vis", "-no-vis"}, &stdout, &stderr)
	if code == 0 {
		t.Fatal("unreadable mesh exited 0")
	}
	if stdout.Len() != 0 {
		t.Fatalf("stdout = %q", stdout.String())
	}
	if !mesh.Ready && !strings.Contains(stderr.String(), "ReadMeshFile") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}
