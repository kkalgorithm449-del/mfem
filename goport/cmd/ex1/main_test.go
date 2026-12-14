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
	"sort"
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
	code := run([]string{"-m", centerQuadPath(t), "-o", "4", "-r", "0", "-vis"}, io.Discard, &stderr)
	if code == 0 {
		t.Fatal("order 4 exited 0")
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

func writeMesh(t *testing.T, name, text string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func loadSpace(t *testing.T, path string, order int) *discretize.FiniteElementSpace {
	t.Helper()
	m, err := mesh.ReadMeshFile(path)
	if err != nil {
		t.Fatal(err)
	}
	space, err := discretize.NewH1Space(m, order)
	if err != nil {
		t.Fatal(err)
	}
	return space
}

func containsID(ids []int, id int) bool {
	for _, v := range ids {
		if v == id {
			return true
		}
	}
	return false
}

// refCubeMesh is the unit cube with boundary quads written in orders that
// differ from the local face table, so matching cannot depend on winding.
const refCubeMesh = `MFEM mesh v1.0

dimension
3

elements
1
1 5 0 1 2 3 4 5 6 7

boundary
6
1 3 0 3 2 1
2 3 4 5 1 0
3 3 1 2 6 5
4 3 2 3 7 6
5 3 3 0 4 7
6 3 7 6 5 4

vertices
8
3
0 0 0
1 0 0
1 1 0
0 1 0
0 0 1
1 0 1
1 1 1
0 1 1
`

func TestEssentialCubeOrder2(t *testing.T) {
	path := writeMesh(t, "cube.mesh", refCubeMesh)
	var stdout, stderr bytes.Buffer
	x, code := solve([]string{"-m", path, "-o", "2", "-r", "0"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit %d\nstderr: %s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "Number of finite element unknowns: 27\n") {
		t.Fatalf("stdout = %q", out)
	}
	if !strings.Contains(out, "Size of linear system: 27\n") {
		t.Fatalf("stdout = %q", out)
	}
	if x == nil || x.Size() != 27 {
		t.Fatalf("solution size = %v", x)
	}

	space := loadSpace(t, path, 2)
	dofs := space.ElementDofs(0)
	if len(dofs) != 27 {
		t.Fatalf("dofs %v", dofs)
	}
	ess, err := essentialTrueDofs(space, []int{1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	want := append([]int(nil), dofs[:26]...)
	sort.Ints(want)
	if len(ess) != len(want) {
		t.Fatalf("essential %v, want vertices, edge midpoints, and 6 face centers %v", ess, want)
	}
	for i := range want {
		if ess[i] != want[i] {
			t.Fatalf("essential %v, want %v", ess, want)
		}
	}
	if containsID(ess, dofs[26]) {
		t.Fatalf("volume dof %d was marked essential", dofs[26])
	}
	for i := 0; i < 26; i++ {
		if math.Abs(x.At(dofs[i])) > 1e-8 {
			t.Fatalf("boundary dof %d (slot %d) = %v, want 0", dofs[i], i, x.At(dofs[i]))
		}
	}
	if x.At(dofs[26]) <= 1e-8 {
		t.Fatalf("interior dof %d = %v, want positive", dofs[26], x.At(dofs[26]))
	}

	// Only the bottom face (attribute 1) is essential. Its center is slot 20.
	// The other five face centers and the volume dof stay free.
	one, err := essentialTrueDofs(space, []int{1, 0, 0, 0, 0, 0})
	if err != nil {
		t.Fatal(err)
	}
	if len(one) != 9 {
		t.Fatalf("one-face essential %v, want 4 vertices, 4 edge midpoints, and 1 face center", one)
	}
	if !containsID(one, dofs[20]) {
		t.Fatalf("bottom face center %d missing from %v", dofs[20], one)
	}
	for slot := 21; slot <= 26; slot++ {
		if containsID(one, dofs[slot]) {
			t.Fatalf("dof slot %d (%d) marked essential in %v", slot, dofs[slot], one)
		}
	}
	for _, v := range []int{4, 5, 6, 7} {
		if containsID(one, v) {
			t.Fatalf("vertex %d marked essential in %v", v, one)
		}
	}
}

func TestEssentialCubeOrder1(t *testing.T) {
	path := writeMesh(t, "cube.mesh", refCubeMesh)
	space := loadSpace(t, path, 1)
	dofs := space.ElementDofs(0)
	if len(dofs) != 8 {
		t.Fatalf("dofs %v", dofs)
	}
	ess, err := essentialTrueDofs(space, []int{1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(ess) != 8 {
		t.Fatalf("essential %v, want the 8 vertices", ess)
	}
	for i, id := range ess {
		if id != i {
			t.Fatalf("essential %v", ess)
		}
	}
}

func TestEssentialInteriorFaceCenter(t *testing.T) {
	// Two cubes share the face x=1. That face center is interior.
	const twoCubes = `MFEM mesh v1.0

dimension
3

elements
2
1 5 0 1 2 3 4 5 6 7
1 5 1 8 9 2 5 10 11 6

boundary
10
1 3 0 1 2 3
1 3 1 8 9 2
1 3 4 5 6 7
1 3 5 10 11 6
1 3 0 1 5 4
1 3 1 8 10 5
1 3 2 3 7 6
1 3 9 2 6 11
1 3 3 0 4 7
1 3 8 9 11 10

vertices
12
3
0 0 0
1 0 0
1 1 0
0 1 0
0 0 1
1 0 1
1 1 1
0 1 1
2 0 0
2 1 0
2 0 1
2 1 1
`
	path := writeMesh(t, "two.mesh", twoCubes)
	space := loadSpace(t, path, 2)
	if space.TrueVSize() != 45 {
		t.Fatalf("size %d", space.TrueVSize())
	}
	shared := -1
	var volumes []int
	for elem := 0; elem < 2; elem++ {
		dofs := space.ElementDofs(elem)
		verts := space.Mesh().ElemVerts[elem]
		if len(dofs) != 27 || len(verts) != 8 {
			t.Fatalf("elem %d dofs %v verts %v", elem, dofs, verts)
		}
		volumes = append(volumes, dofs[26])
		for fi, loc := range cubeLocalFaces {
			key, ok := canonicalQuad([]int{verts[loc[0]], verts[loc[1]], verts[loc[2]], verts[loc[3]]})
			if !ok {
				t.Fatalf("face %d", fi)
			}
			if key == [4]int{1, 2, 5, 6} {
				if shared >= 0 && shared != dofs[8+12+fi] {
					t.Fatalf("shared face dofs %d and %d", shared, dofs[8+12+fi])
				}
				shared = dofs[8+12+fi]
			}
		}
	}
	if shared < 0 {
		t.Fatal("shared face center not found")
	}
	if len(volumes) != 2 || volumes[0] == volumes[1] || volumes[0] == shared || volumes[1] == shared {
		t.Fatalf("volumes %v shared %d", volumes, shared)
	}
	ess, err := essentialTrueDofs(space, []int{1})
	if err != nil {
		t.Fatal(err)
	}
	free := map[int]struct{}{shared: {}, volumes[0]: {}, volumes[1]: {}}
	if len(ess) != space.TrueVSize()-len(free) {
		t.Fatalf("essential count %d, free dofs %v, size %d", len(ess), free, space.TrueVSize())
	}
	for _, id := range ess {
		if _, ok := free[id]; ok {
			t.Fatalf("free dof %d marked essential in %v", id, ess)
		}
	}
	for id := 0; id < space.TrueVSize(); id++ {
		_, isFree := free[id]
		if isFree == containsID(ess, id) {
			t.Fatalf("dof %d free=%v essential=%v", id, isFree, containsID(ess, id))
		}
	}

	var stdout, stderr bytes.Buffer
	x, code := solve([]string{"-m", path, "-o", "2", "-r", "0"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit %d\nstderr: %s", code, stderr.String())
	}
	for _, id := range ess {
		if math.Abs(x.At(id)) > 1e-8 {
			t.Fatalf("boundary dof %d = %v, want 0", id, x.At(id))
		}
	}
	for id := range free {
		if x.At(id) <= 1e-8 {
			t.Fatalf("interior dof %d = %v, want positive", id, x.At(id))
		}
	}
}

func TestEssentialTriangleOrder2(t *testing.T) {
	// Two triangles share an edge. That midpoint stays free, and no extra
	// face dof is marked.
	const twoTris = `MFEM mesh v1.0

dimension
2

elements
2
1 2 0 1 2
1 2 1 3 2

boundary
4
1 1 0 1
1 1 0 2
1 1 1 3
1 1 2 3

vertices
4
2
0 0
1 0
0 1
1 1
`
	path := writeMesh(t, "tris.mesh", twoTris)
	space := loadSpace(t, path, 2)
	if space.TrueVSize() != 9 {
		t.Fatalf("size %d", space.TrueVSize())
	}
	d0 := space.ElementDofs(0)
	d1 := space.ElementDofs(1)
	// Element 0 local edge 1 is (1,2). Element 1 local edge 2 is (2,1).
	if len(d0) != 6 || len(d1) != 6 || d0[4] != d1[5] {
		t.Fatalf("dofs %v %v", d0, d1)
	}
	ess, err := essentialTrueDofs(space, []int{1})
	if err != nil {
		t.Fatal(err)
	}
	if len(ess) != 8 {
		t.Fatalf("essential %v, want 4 vertices and 4 boundary edge midpoints", ess)
	}
	if containsID(ess, d0[4]) {
		t.Fatalf("interior edge dof %d marked essential", d0[4])
	}

	const tet = `MFEM mesh v1.0

dimension
3

elements
1
1 4 0 1 2 3

boundary
4
1 2 0 1 2
1 2 0 1 3
1 2 1 2 3
1 2 0 2 3

vertices
4
3
0 0 0
1 0 0
0 1 0
0 0 1
`
	tetPath := writeMesh(t, "tet.mesh", tet)
	tetSpace := loadSpace(t, tetPath, 2)
	tetDofs := tetSpace.ElementDofs(0)
	if len(tetDofs) != 10 || tetSpace.TrueVSize() != 10 {
		t.Fatalf("tet dofs %v", tetDofs)
	}
	tetEss, err := essentialTrueDofs(tetSpace, []int{1})
	if err != nil {
		t.Fatal(err)
	}
	if len(tetEss) != 10 {
		t.Fatalf("tet essential %v, want the 4 vertices and 6 edge midpoints", tetEss)
	}
}
