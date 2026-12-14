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

package mesh_test

import (
	"reflect"
	"strings"
	"testing"

	"mfem.org/goport/mesh"
)

func TestInlineQuad1x1Unchanged(t *testing.T) {
	m := readString(t, `
MFEM INLINE mesh v1.0
type = quad
nx = 1
ny = 1
sx = 2
sy = 3
`)
	if m.NE() != 1 || m.NV() != 4 || m.NBE() != 4 {
		t.Fatalf("1x1 NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
	// A 1x1 curve is the single cell (0,0). Vertex indices match the
	// lexicographic formula: ind0=0, ind1=1, ind2=3, ind3=2.
	if m.ElemGeom[0] != mesh.Square || !reflect.DeepEqual(m.ElemVerts[0], []int{0, 1, 3, 2}) {
		t.Fatalf("1x1 element %s %v", m.ElemGeom[0], m.ElemVerts[0])
	}
	wantV := [][3]float64{{0, 0, 0}, {2, 0, 0}, {0, 3, 0}, {2, 3, 0}}
	if !reflect.DeepEqual(m.Vertices, wantV) {
		t.Fatalf("vertices %v", m.Vertices)
	}
}

func TestInlineQuad2x2HilbertOrder(t *testing.T) {
	// Direct transcription of NCMesh::GridSfcOrdering2D(2, 2), which calls
	// HilbertSfc2D(0, 0, ax=2, ay=0, bx=0, by=2) because width >= height.
	//
	//   w=|2|=2, h=|2|=2, dax,day=1,0, dbx,dby=0,1
	//   ax2,ay2=1,0  bx2,by2=0,1  w2=1 h2=1
	//   2*w=4, 3*h=6, so this is the standard case (not the long split).
	//   h2 is odd, but h=2 is not > 2, so (bx2,by2) stays (0,1).
	//
	//   call  start (x,y)   (ax,ay)  (bx,by)   fill
	//   1     (0,0)         (0,1)    (1,0)     w=h=1 row along (0,1): (0,0)
	//   2     (0,1)         (2,0)    (0,1)     h=1 row along (1,0): (0,1), (1,1)
	//   3     (1,0)         (0,-1)   (-1,0)    w=h=1 row along (0,-1): (1,0)
	//
	//   Call 3's start is x+(ax-dax)+(bx2-dbx)=0+(2-1)+(0-0)=1,
	//   y+(ay-day)+(by2-dby)=0+(0-0)+(1-1)=0,
	//   with direction (-bx2,-by2)=(0,-1) and (-(ax-ax2),-(ay-ay2))=(-1,0).
	//
	// Curve: (0,0), (0,1), (1,1), (1,0).
	// Lexicographic i-then-j is (0,0), (1,0), (0,1), (1,1).
	const nx, ny = 2, 2
	wantCells := [][2]int{{0, 0}, {0, 1}, {1, 1}, {1, 0}}
	lexCells := [][2]int{{0, 0}, {1, 0}, {0, 1}, {1, 1}}
	if reflect.DeepEqual(wantCells, lexCells) {
		t.Fatal("2x2 Hilbert order matches lexicographic order; the transcription is wrong")
	}

	m := readString(t, `
MFEM INLINE mesh v1.0
type = quad
nx = 2
ny = 2
sx = 1
sy = 1
`)
	if m.NE() != 4 || m.NV() != 9 {
		t.Fatalf("2x2 NE=%d NV=%d", m.NE(), m.NV())
	}
	// x-then-y vertex loop is unchanged: index = i + j*(nx+1), coordinate (i/nx, j/ny).
	for j := 0; j <= ny; j++ {
		for i := 0; i <= nx; i++ {
			v := m.Vertices[i+j*(nx+1)]
			if !near(v, float64(i)/float64(nx), float64(j)/float64(ny), 0) {
				t.Fatalf("vertex (%d,%d) = %v", i, j, v)
			}
		}
	}

	got := make([][2]int, 0, m.NE())
	seen := map[[2]int]bool{}
	for k := 0; k < m.NE(); k++ {
		ev := m.ElemVerts[k]
		i := ev[0] % (nx + 1)
		j := ev[0] / (nx + 1)
		cell := [2]int{i, j}
		if seen[cell] {
			t.Fatalf("cell %v repeated at element %d", cell, k)
		}
		seen[cell] = true
		// Same vertex index formulas as Mesh::Make2D.
		want := []int{
			i + j*(nx+1),
			i + 1 + j*(nx+1),
			i + 1 + (j+1)*(nx+1),
			i + (j+1)*(nx+1),
		}
		if m.ElemGeom[k] != mesh.Square || !reflect.DeepEqual(ev, want) {
			t.Fatalf("elem %d geom %s verts %v, cell (%d,%d) want %v", k, m.ElemGeom[k], ev, i, j, want)
		}
		got = append(got, cell)
	}
	if !reflect.DeepEqual(got, wantCells) {
		t.Fatalf("element cells %v, transcription %v", got, wantCells)
	}
	if reflect.DeepEqual(got, lexCells) {
		t.Fatal("2x2 curve matched lexicographic order")
	}
}

func TestInlineQuad2x3HeightMajor(t *testing.T) {
	// GridSfcOrdering2D(2, 3) takes the height-major call
	// HilbertSfc2D(0, 0, ax=0, ay=3, bx=2, by=0) because height > width.
	//
	//   w=3, h=2, so 2*w == 3*h and this is the standard case.
	//   h=2, so the odd-half adjustment is skipped.
	//   call 1, row w=h=1: (0,0)
	//   call 2, row h=1 along +y from (1,0): (1,0), (1,1), (1,2)
	//   call 3 starts at y+(ay-day)+(by2-dby)=0+(3-1)+(0-0)=2
	//     and column-fills w=1 along -y: (0,2), (0,1)
	//
	// Curve: (0,0), (1,0), (1,1), (1,2), (0,2), (0,1).
	m := readString(t, `
MFEM INLINE mesh v1.0
type = quad
nx = 2
ny = 3
sx = 1
sy = 1
`)
	want := [][2]int{{0, 0}, {1, 0}, {1, 1}, {1, 2}, {0, 2}, {0, 1}}
	lex := [][2]int{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0, 2}, {1, 2}}
	got := quadCells(t, m, 2, 3)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("cells %v, transcription %v", got, want)
	}
	if reflect.DeepEqual(got, lex) {
		t.Fatal("2x3 curve matched lexicographic order")
	}
}

func TestInlineHex2x2HilbertOrder(t *testing.T) {
	// GridSfcOrdering3D(2, 2, 2) calls
	// HilbertSfc3D(0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2).
	// w=h=d=2, so 2*w is not greater than 3*h and 3*h is not greater than 4*d.
	// That is the regular five-part split. Each part is a trivial fill:
	//
	//   part   start     step                         cells
	//   1      (0,0,0)   one point                    (0,0,0)
	//   2      (0,1,0)   +z, length 2                 (0,1,0), (0,1,1)
	//   3      (0,0,1)   +x, length 2                 (0,0,1), (1,0,1)
	//   4      (1,1,1)   -z, length 2                 (1,1,1), (1,1,0)
	//   5      (1,0,0)   one point                    (1,0,0)
	//
	// Part 3 starts at (bx2-dbx)+(cx-dcx) = (0-0)+(0-0) = 0 in x,
	// (by2-dby)+(cy-dcy) = (1-1)+(0-0) = 0 in y, (bz2-dbz)+(cz-dcz) = (0-0)+(2-1) = 1 in z.
	// Part 4 starts at (ax-dax)+bx2+(cx-dcx) = (2-1)+0+0 = 1 in x and
	// (ay-day)+by2+(cy-dcy) = 0+1+0 = 1 in y, (az-daz)+bz2+(cz-dcz) = 0+0+1 = 1 in z.
	const n = 2
	m := readString(t, `
MFEM INLINE mesh v1.0
type = hex
nx = 2
ny = 2
nz = 2
sx = 1
sy = 1
sz = 1
`)
	if m.NE() != 8 || m.NV() != 27 {
		t.Fatalf("2x2x2 NE=%d NV=%d", m.NE(), m.NV())
	}
	for z := 0; z <= n; z++ {
		for y := 0; y <= n; y++ {
			for x := 0; x <= n; x++ {
				v := m.Vertices[x+(y+z*(n+1))*(n+1)]
				if !near(v, float64(x)/float64(n), float64(y)/float64(n), float64(z)/float64(n)) {
					t.Fatalf("vertex (%d,%d,%d) = %v", x, y, z, v)
				}
			}
		}
	}
	want := [][3]int{
		{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1},
		{1, 0, 1}, {1, 1, 1}, {1, 1, 0}, {1, 0, 0},
	}
	lex := [][3]int{
		{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
		{0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1},
	}
	got := make([][3]int, 0, m.NE())
	seen := map[[3]int]bool{}
	for k := 0; k < m.NE(); k++ {
		ev := m.ElemVerts[k]
		// Inverse of VTX(x,y,z) = x+(y+z*(ny+1))*(nx+1) at the base corner.
		stride := n + 1
		x := ev[0] % stride
		y := (ev[0] / stride) % stride
		z := ev[0] / (stride * stride)
		cell := [3]int{x, y, z}
		if seen[cell] {
			t.Fatalf("cell %v repeated at element %d", cell, k)
		}
		seen[cell] = true
		base := x + (y+z*stride)*stride
		plane := stride * stride
		wantVerts := []int{
			base, base + 1, base + 1 + stride, base + stride,
			base + plane, base + 1 + plane, base + 1 + stride + plane, base + stride + plane,
		}
		if m.ElemGeom[k] != mesh.Cube || !reflect.DeepEqual(ev, wantVerts) {
			t.Fatalf("elem %d verts %v, cell %v want %v", k, ev, cell, wantVerts)
		}
		got = append(got, cell)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("element cells %v, transcription %v", got, want)
	}
	if reflect.DeepEqual(got, lex) {
		t.Fatal("2x2x2 curve matched lexicographic order")
	}
}

func quadCells(t *testing.T, m *mesh.Mesh, nx, ny int) [][2]int {
	t.Helper()
	if m.NE() != nx*ny {
		t.Fatalf("NE=%d, want %d", m.NE(), nx*ny)
	}
	got := make([][2]int, 0, m.NE())
	seen := map[[2]int]bool{}
	for k := 0; k < m.NE(); k++ {
		ev := m.ElemVerts[k]
		i := ev[0] % (nx + 1)
		j := ev[0] / (nx + 1)
		cell := [2]int{i, j}
		if seen[cell] || i < 0 || i >= nx || j < 0 || j >= ny {
			t.Fatalf("elem %d cell %v verts %v", k, cell, ev)
		}
		seen[cell] = true
		want := []int{
			i + j*(nx+1),
			i + 1 + j*(nx+1),
			i + 1 + (j+1)*(nx+1),
			i + (j+1)*(nx+1),
		}
		if m.ElemGeom[k] != mesh.Square || !reflect.DeepEqual(ev, want) {
			t.Fatalf("elem %d verts %v want %v", k, ev, want)
		}
		got = append(got, cell)
	}
	return got
}

func TestInlineTriStaysLexicographic(t *testing.T) {
	// Make2D applies the curve only when the element type is quadrilateral.
	m := readString(t, strings.TrimSpace(`
MFEM INLINE mesh v1.0
type = tri
nx = 2
ny = 1
sx = 1
sy = 1
`)+"\n")
	if m.NE() != 4 {
		t.Fatalf("NE=%d", m.NE())
	}
	// Cell (0,0) then (1,0), two triangles each, i fastest.
	want := [][]int{{0, 4, 3}, {0, 1, 4}, {1, 5, 4}, {1, 2, 5}}
	for i, v := range want {
		if !reflect.DeepEqual(m.ElemVerts[i], v) {
			t.Fatalf("tri %d %v want %v", i, m.ElemVerts[i], v)
		}
	}
}
