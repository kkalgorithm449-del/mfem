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

// Package reference checks the recorded unrefined center-quad nodal values.
// The test stays inside the standard library and does not import fem or
// discretize, so it remains valid while those packages are edited.
package reference

import (
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// TestCenterQuadVertex4 parses testdata/center-quad.sol.txt and checks vertex
// 4 against 1/12. The file is five lines: four zeros, then the center value.
// This does not solve a system.
func TestCenterQuadVertex4(t *testing.T) {
	path := filepath.Join("..", "..", "testdata", "center-quad.sol.txt")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	text := strings.TrimSpace(string(data))
	if text == "" {
		t.Fatal("solution file is empty")
	}
	lines := strings.Split(text, "\n")
	if len(lines) != 5 {
		t.Fatalf("got %d lines, want 5 (four zeros and 1/12)", len(lines))
	}
	vals := make([]float64, 5)
	for i, line := range lines {
		field := strings.TrimSpace(line)
		v, err := strconv.ParseFloat(field, 64)
		if err != nil {
			t.Fatalf("line %d %q: %v", i+1, line, err)
		}
		vals[i] = v
	}

	const tol = 1e-15
	for i := 0; i < 4; i++ {
		if math.Abs(vals[i]) > tol {
			t.Errorf("vertex %d = %g, want 0", i, vals[i])
		}
	}
	const want = 1.0 / 12.0
	if math.Abs(vals[4]-want) > tol {
		t.Errorf("vertex 4 = %.17g, want 1/12 (%.17g)", vals[4], want)
	}
}
