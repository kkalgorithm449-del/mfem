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
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

func TestCenterQuadOrder0(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"-m", testdata("center-quad.mesh"), "-o", "0"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit %d\nstderr: %s", code, stderr.String())
	}
	if stderr.Len() != 0 {
		t.Fatalf("stderr = %q", stderr.String())
	}
	got := stdout.String()
	if !strings.Contains(got, "Number of finite element unknowns: 4\n") {
		t.Fatalf("stdout = %q", got)
	}
	norm := l2NormFromOutput(t, got)
	if math.IsNaN(norm) || math.IsInf(norm, 0) || norm <= 0 || norm >= 1 {
		t.Fatalf("L2 norm = %v, want a finite value in (0, 1); stdout = %q", norm, got)
	}
}

func TestCenterQuadOrder1(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"-m", testdata("center-quad.mesh"), "-o", "1"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit %d\nstderr: %s", code, stderr.String())
	}
	got := stdout.String()
	if !strings.Contains(got, "Number of finite element unknowns: 12\n") {
		t.Fatalf("stdout = %q", got)
	}
	norm := l2NormFromOutput(t, got)
	if math.IsNaN(norm) || math.IsInf(norm, 0) || norm <= 0 {
		t.Fatalf("L2 norm = %v, stdout = %q", norm, got)
	}
}

func TestZeroTimeStep(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"-m", testdata("center-quad.mesh"), "-o", "0", "-dt", "0", "-t", "0.05"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit %d\nstderr: %s", code, stderr.String())
	}
	norm := l2NormFromOutput(t, stdout.String())
	// u = 1 on the unit square, and a zero step does not change it.
	if math.Abs(norm-1) > 1e-12 {
		t.Fatalf("L2 norm = %v, want 1", norm)
	}
}

func l2NormFromOutput(t *testing.T, out string) float64 {
	t.Helper()
	const prefix = "L2 norm of u: "
	unk := strings.Index(out, "Number of finite element unknowns:")
	lineAt := strings.Index(out, prefix)
	if unk < 0 || lineAt < unk {
		t.Fatalf("stdout = %q", out)
	}
	rest := out[lineAt+len(prefix):]
	line, _, _ := strings.Cut(rest, "\n")
	v, err := strconv.ParseFloat(line, 64)
	if err != nil {
		t.Fatalf("parse %q: %v", line, err)
	}
	return v
}

func TestOrderRejected(t *testing.T) {
	var stderr bytes.Buffer
	code := run([]string{"-m", testdata("center-quad.mesh"), "-o", "2"}, io.Discard, &stderr)
	if code == 0 {
		t.Fatal("order 2 exited 0")
	}
	if !strings.Contains(stderr.String(), "order") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}

func TestMeshRequired(t *testing.T) {
	var stderr bytes.Buffer
	code := run([]string{"-o", "0"}, io.Discard, &stderr)
	if code == 0 {
		t.Fatal("missing -m exited 0")
	}
	if !strings.Contains(stderr.String(), "-m") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}

func TestNonTriangle(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "square.mesh")
	body := `MFEM mesh v1.0

dimension
2

elements
1
1 3 0 1 2 3

boundary
4
1 1 0 1
1 1 1 2
1 1 2 3
1 1 3 0

vertices
4
2
0 0
1 0
1 1
0 1
`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	code := run([]string{"-m", path, "-o", "0"}, &stdout, &stderr)
	if code == 0 {
		t.Fatal("non-triangle mesh exited 0")
	}
	if stdout.Len() != 0 {
		t.Fatalf("stdout = %q", stdout.String())
	}
	if !strings.Contains(stderr.String(), "triangle") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}

func testdata(name string) string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", name)
}
