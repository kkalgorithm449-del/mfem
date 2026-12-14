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
	"strings"
	"testing"

	"mfem.org/goport/fem/discretize"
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
	code := run([]string{"-m", centerQuadPath(t), "-o", "3", "-r", "0", "-vis"}, io.Discard, &stderr)
	if code == 0 {
		t.Fatal("order 3 exited 0")
	}
	if !strings.Contains(stderr.String(), "order") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}

func centerQuadPath(t *testing.T) string {
	t.Helper()
	path := filepath.Join("..", "..", "testdata", "center-quad.mesh")
	if _, err := os.Stat(path); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestCenterQuadOrder1(t *testing.T) {
	var stdout, stderr bytes.Buffer
	x, code := solve([]string{"-m", centerQuadPath(t), "-o", "1", "-r", "0", "-no-vis"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit %d\nstderr: %s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "Number of finite element unknowns: 5\n") {
		t.Fatalf("stdout = %q", out)
	}
	if !strings.Contains(out, "Size of linear system: 5\n") {
		t.Fatalf("stdout = %q", out)
	}
	if x == nil || x.Size() != 5 {
		t.Fatalf("solution size = %v", x)
	}
	for _, i := range []int{0, 1, 2, 3} {
		if math.Abs(x.At(i)) > 1e-8 {
			t.Fatalf("corner %d = %v, want 0", i, x.At(i))
		}
	}
	if math.Abs(x.At(4)-1.0/12.0) > 1e-8 {
		t.Fatalf("center = %v, want 1/12", x.At(4))
	}
}

func TestSquareOrder2(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "square.mesh")
	meshText := `MFEM mesh v1.0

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
	if err := os.WriteFile(path, []byte(meshText), 0o644); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	x, code := solve([]string{"-m", path, "-o", "2", "-r", "0", "-vis", "-no-vis"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit %d\nstderr: %s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "Number of finite element unknowns:") || !strings.Contains(out, "Size of linear system:") {
		t.Fatalf("stdout = %q", out)
	}
	m, err := mesh.ReadMeshFile(path)
	if err != nil {
		t.Fatal(err)
	}
	space, err := discretize.NewH1Space(m, 2)
	if err != nil {
		t.Fatal(err)
	}
	dofs := space.ElementDofs(0)
	edges := space.Edges()
	if len(dofs) != 9 || len(edges) != 4 {
		t.Fatalf("dofs %v edges %v", dofs, edges)
	}
	// Basis order is vertices, then edge midpoints, then the interior node.
	for i := 0; i < 8; i++ {
		if math.Abs(x.At(dofs[i])) > 1e-8 {
			t.Fatalf("boundary dof %d (slot %d) = %v, want 0", dofs[i], i, x.At(dofs[i]))
		}
	}
	if x.At(dofs[8]) <= 1e-8 {
		t.Fatalf("interior dof %d = %v, want positive", dofs[8], x.At(dofs[8]))
	}
	ess, err := essentialTrueDofs(space, []int{1})
	if err != nil {
		t.Fatal(err)
	}
	if len(ess) != 8 {
		t.Fatalf("essential dofs = %v, want 8 boundary dofs", ess)
	}
	for _, id := range ess {
		if id == dofs[8] {
			t.Fatalf("interior dof %d was marked essential", id)
		}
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
