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

package golden

import (
	"os"
	"strconv"
	"strings"
	"testing"
)

// TestCenterQuadOracle parses testdata/center-quad.sol.txt and checks the
// analytic nodal values. It does not run a solver and does not call
// scripts/golden-ex1.sh.
func TestCenterQuadOracle(t *testing.T) {
	const path = "../../testdata/center-quad.sol.txt"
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
		t.Fatalf("got %d lines, want 5 nodal values in mesh order", len(lines))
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
		if !Near(vals[i], 0, tol) {
			t.Errorf("vertex %d = %g, want 0", i, vals[i])
		}
	}
	if !Near(vals[4], 1.0/12.0, tol) {
		t.Errorf("vertex 4 = %g, want 1/12", vals[4])
	}
	if Near(1.0/12.0, 0, tol) {
		t.Error("Near(1/12, 0, 1e-15) returned true")
	}
}
