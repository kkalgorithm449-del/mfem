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
	"math"
	"reflect"
	"strings"
	"testing"

	"mfem.org/goport/mesh"
)

func TestGeometryCounts(t *testing.T) {
	// fem/geom.hpp Geometry::NumVerts, NumEdges, NumFaces.
	wantV := []int{1, 2, 3, 4, 4, 8, 6, 5}
	wantE := []int{0, 1, 3, 4, 6, 12, 9, 8}
	wantF := []int{0, 0, 1, 1, 4, 6, 5, 5}
	for i := 0; i < len(wantV); i++ {
		g := mesh.Geom(i)
		if mesh.NumVerts(g) != wantV[i] || mesh.NumEdges(g) != wantE[i] || mesh.NumFaces(g) != wantF[i] {
			t.Fatalf("%s verts=%d edges=%d faces=%d", g, mesh.NumVerts(g), mesh.NumEdges(g), mesh.NumFaces(g))
		}
	}
	if mesh.NumVerts(mesh.Invalid) != 0 || mesh.NumEdges(mesh.Geom(8)) != 0 || mesh.NumFaces(mesh.Geom(9)) != 0 {
		t.Fatal("unknown geometry reported a positive count")
	}
}

func TestUnimplementedSources(t *testing.T) {
	got := []string{
		mesh.UnimplementedNCMesh,
		mesh.UnimplementedNURBS,
		mesh.UnimplementedPMesh,
		mesh.UnimplementedPUMI,
	}
	want := []string{"ncmesh.cpp", "nurbs refinement", "pmesh.cpp", "pumi.cpp"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("unimplemented %v", got)
	}
}

func TestAttributes(t *testing.T) {
	m := &mesh.Mesh{
		ElemAttr: []int{3, 1, 3, 2},
		BdrAttr:  []int{4, 4, 1},
	}
	if !reflect.DeepEqual(m.Attributes(), []int{1, 2, 3}) || m.MaxAttribute() != 3 {
		t.Fatalf("attrs %v max %d", m.Attributes(), m.MaxAttribute())
	}
	if !reflect.DeepEqual(m.BdrAttributes(), []int{1, 4}) {
		t.Fatalf("bdr %v", m.BdrAttributes())
	}
	tet := readFile(t, "../../data/beam-tet.mesh")
	if tet.Dimension() != 3 || tet.NE() != 48 || tet.NV() != 36 {
		t.Fatalf("beam-tet dim=%d NE=%d NV=%d", tet.Dimension(), tet.NE(), tet.NV())
	}
	if !reflect.DeepEqual(tet.Attributes(), []int{1, 2}) || tet.MaxAttribute() != 2 {
		t.Fatalf("beam-tet attrs %v", tet.Attributes())
	}
}

func TestInlineTetAndHex(t *testing.T) {
	tet := readFile(t, "../../data/inline-tet.mesh")
	if tet.Dimension() != 3 || tet.NE() != 384 || tet.NV() != 125 || tet.NBE() != 192 {
		t.Fatalf("inline-tet dim=%d NE=%d NV=%d NBE=%d", tet.Dimension(), tet.NE(), tet.NV(), tet.NBE())
	}
	if tet.ElemGeom[0] != mesh.Tetrahedron || !reflect.DeepEqual(tet.ElemVerts[0], []int{0, 1, 6, 31}) {
		t.Fatalf("first tet %s %v", tet.ElemGeom[0], tet.ElemVerts[0])
	}
	if !near(tet.Vertices[0], 0, 0, 0) || !near(tet.Vertices[1], 0.25, 0, 0) || !near(tet.Vertices[124], 1, 1, 1) {
		t.Fatalf("corners %v %v %v", tet.Vertices[0], tet.Vertices[1], tet.Vertices[124])
	}
	if !reflect.DeepEqual(tet.BdrAttributes(), []int{1, 2, 3, 4, 5, 6}) {
		t.Fatalf("tet bdr attrs %v", tet.BdrAttributes())
	}
	if tet.BdrGeom[0] != mesh.Triangle || !reflect.DeepEqual(tet.BdrVerts[0], []int{0, 5, 6}) {
		t.Fatalf("first boundary %s %v", tet.BdrGeom[0], tet.BdrVerts[0])
	}

	hex := readFile(t, "../../data/inline-hex.mesh")
	if hex.Dimension() != 3 || hex.NE() != 64 || hex.NV() != 125 || hex.NBE() != 96 {
		t.Fatalf("inline-hex dim=%d NE=%d NV=%d NBE=%d", hex.Dimension(), hex.NE(), hex.NV(), hex.NBE())
	}
	// GridSfcOrdering3D(4, 4, 4) starts at cell (0, 0, 0). Those eight
	// indices are VTX for that cell on a 4x4x4 grid.
	if hex.ElemGeom[0] != mesh.Cube || !reflect.DeepEqual(hex.ElemVerts[0], []int{0, 1, 6, 5, 25, 26, 31, 30}) {
		t.Fatalf("first hex %s %v", hex.ElemGeom[0], hex.ElemVerts[0])
	}
	if !reflect.DeepEqual(hex.Attributes(), []int{1}) {
		t.Fatalf("hex attrs %v", hex.Attributes())
	}

	wedge := readFile(t, "../../data/inline-wedge.mesh")
	if wedge.Dimension() != 3 || wedge.NE() != 128 || wedge.NV() != 125 || wedge.ElemGeom[0] != mesh.Wedge {
		t.Fatalf("inline-wedge dim=%d NE=%d NV=%d geom=%s", wedge.Dimension(), wedge.NE(), wedge.NV(), wedge.ElemGeom[0])
	}
	pyr := readFile(t, "../../data/inline-pyramid.mesh")
	if pyr.Dimension() != 3 || pyr.NE() != 48 || pyr.NV() != 35 || pyr.ElemGeom[0] != mesh.Pyramid {
		t.Fatalf("inline-pyramid dim=%d NE=%d NV=%d geom=%s", pyr.Dimension(), pyr.NE(), pyr.NV(), pyr.ElemGeom[0])
	}
}

func TestTetRefinement(t *testing.T) {
	m := readString(t, `
MFEM mesh v1.0
dimension
3
elements
1
1 4 0 1 2 3
boundary
4
1 2 1 2 3
1 2 0 3 2
1 2 0 1 3
1 2 0 2 1
vertices
4
3
0 0 0
1 0 0
0 1 0
0 0 1
`)
	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if m.NE() != 8 || m.NV() != 10 || m.NBE() != 16 {
		t.Fatalf("refined tet NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
	want := [][][3]float64{
		{{0, 0, 0}, {0.5, 0, 0}, {0, 0.5, 0}, {0, 0, 0.5}},
		{{0.5, 0, 0}, {1, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}},
		{{0, 0.5, 0}, {0.5, 0.5, 0}, {0, 1, 0}, {0, 0.5, 0.5}},
		{{0, 0, 0.5}, {0.5, 0, 0.5}, {0, 0.5, 0.5}, {0, 0, 1}},
		{{0.5, 0, 0}, {0, 0.5, 0.5}, {0, 0.5, 0}, {0, 0, 0.5}},
		{{0.5, 0, 0}, {0, 0.5, 0.5}, {0, 0, 0.5}, {0.5, 0, 0.5}},
		{{0.5, 0, 0}, {0, 0.5, 0.5}, {0.5, 0, 0.5}, {0.5, 0.5, 0}},
		{{0.5, 0, 0}, {0, 0.5, 0.5}, {0.5, 0.5, 0}, {0, 0.5, 0}},
	}
	sum := 0.0
	for i, pts := range want {
		got := elemCoords(m, i)
		if len(got) != 4 || m.ElemGeom[i] != mesh.Tetrahedron || m.ElemAttr[i] != 1 {
			t.Fatalf("child %d geom %s n=%d attr %d", i, m.ElemGeom[i], len(got), m.ElemAttr[i])
		}
		for k, p := range pts {
			if !near(got[k], p[0], p[1], p[2]) {
				t.Fatalf("child %d vert %d got %v want %v", i, k, got[k], p)
			}
		}
		vol := tetVolume(got)
		if vol <= 0 {
			t.Fatalf("child %d volume %v", i, vol)
		}
		sum += vol
	}
	if math.Abs(sum-1.0/6.0) > 1e-12 {
		t.Fatalf("volume sum %v", sum)
	}
	if countNear(m, 0.5, 0, 0) != 1 {
		t.Fatal("edge midpoint was not shared")
	}

	grid := readFile(t, "../../data/inline-tet.mesh")
	parent := signedTetVolume(grid)
	if err := grid.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if grid.NE() != 3072 || grid.NV() != 729 || grid.NBE() != 768 {
		t.Fatalf("refined inline-tet NE=%d NV=%d NBE=%d", grid.NE(), grid.NV(), grid.NBE())
	}
	if math.Abs(signedTetVolume(grid)-parent) > 1e-9 || math.Abs(parent-1) > 1e-9 {
		t.Fatalf("volume parent %v child %v", parent, signedTetVolume(grid))
	}
}

func TestHexRefinement(t *testing.T) {
	m := readString(t, `
MFEM mesh v1.0
dimension
3
elements
1
1 5 0 1 2 3 4 5 6 7
boundary
6
1 3 3 2 1 0
1 3 0 1 5 4
1 3 1 2 6 5
1 3 2 3 7 6
1 3 3 0 4 7
1 3 4 5 6 7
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
`)
	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	// 8 corners + 12 edge midpoints + 6 face centers + 1 body center.
	// Boundary quads reuse those face centers.
	if m.NE() != 8 || m.NV() != 27 || m.NBE() != 24 {
		t.Fatalf("refined cube NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
	expect3(t, m, 0, [][3]float64{
		{0, 0, 0}, {0.5, 0, 0}, {0.5, 0.5, 0}, {0, 0.5, 0},
		{0, 0, 0.5}, {0.5, 0, 0.5}, {0.5, 0.5, 0.5}, {0, 0.5, 0.5},
	})
	expect3(t, m, 1, [][3]float64{
		{0.5, 0, 0}, {1, 0, 0}, {1, 0.5, 0}, {0.5, 0.5, 0},
		{0.5, 0, 0.5}, {1, 0, 0.5}, {1, 0.5, 0.5}, {0.5, 0.5, 0.5},
	})
	sum := 0.0
	for i := 0; i < m.NE(); i++ {
		if m.ElemGeom[i] != mesh.Cube || m.ElemAttr[i] != 1 {
			t.Fatalf("child %d geom %s attr %d", i, m.ElemGeom[i], m.ElemAttr[i])
		}
		vol := hexVolume(elemCoords(m, i))
		if math.Abs(vol-0.125) > 1e-12 {
			t.Fatalf("child %d volume %v coords %v", i, vol, elemCoords(m, i))
		}
		sum += vol
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Fatalf("hex volume sum %v", sum)
	}
	if countNear(m, 0.5, 0.5, 0) != 1 {
		t.Fatal("bottom face center was not shared with the boundary")
	}

	beam := readFile(t, "../../data/beam-hex.mesh")
	if beam.Dimension() != 3 || beam.NE() != 8 || beam.NV() != 36 || beam.ElemGeom[0] != mesh.Cube {
		t.Fatalf("beam-hex dim=%d NE=%d NV=%d geom=%s", beam.Dimension(), beam.NE(), beam.NV(), beam.ElemGeom[0])
	}
	if !reflect.DeepEqual(beam.ElemVerts[0], []int{0, 1, 10, 9, 18, 19, 28, 27}) {
		t.Fatalf("cube vertices %v", beam.ElemVerts[0])
	}
	orig := append([][3]float64(nil), beam.Vertices...)
	if err := beam.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if beam.NE() != 64 || beam.NV() != 153 || beam.NBE() != 136 {
		t.Fatalf("refined beam-hex NE=%d NV=%d NBE=%d", beam.NE(), beam.NV(), beam.NBE())
	}
	for i, v := range orig {
		if beam.Vertices[i] != v {
			t.Fatalf("vertex %d moved", i)
		}
	}

	grid := readFile(t, "../../data/inline-hex.mesh")
	if err := grid.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if grid.NE() != 512 || grid.NV() != 729 || grid.NBE() != 384 {
		t.Fatalf("refined inline-hex NE=%d NV=%d NBE=%d", grid.NE(), grid.NV(), grid.NBE())
	}
	if math.Abs(signedHexVolume(grid)-1) > 1e-9 {
		t.Fatalf("inline-hex volume %v", signedHexVolume(grid))
	}
}

func TestVTKBeamTet(t *testing.T) {
	m := readFile(t, "../../data/beam-tet.vtk")
	if m.Dimension() != 3 || m.NE() != 48 || m.NV() != 36 || m.NBE() != 0 {
		t.Fatalf("beam-tet.vtk dim=%d NE=%d NV=%d NBE=%d", m.Dimension(), m.NE(), m.NV(), m.NBE())
	}
	if m.ElemGeom[0] != mesh.Tetrahedron || !reflect.DeepEqual(m.ElemVerts[0], []int{0, 18, 19, 28}) {
		t.Fatalf("first cell %s %v", m.ElemGeom[0], m.ElemVerts[0])
	}
	if !near(m.Vertices[0], 0, 0, 0) || !near(m.Vertices[8], 8, 0, 0) {
		t.Fatalf("points %v %v", m.Vertices[0], m.Vertices[8])
	}
	if !reflect.DeepEqual(m.Attributes(), []int{1, 2}) {
		t.Fatalf("attrs %v", m.Attributes())
	}
	for _, g := range m.ElemGeom {
		if g != mesh.Tetrahedron {
			t.Fatalf("geom %s", g)
		}
	}

	_, err := mesh.ReadMesh(strings.NewReader("<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\"/>\n"))
	if err == nil || !strings.Contains(err.Error(), "XML") {
		t.Fatalf("xml error %v", err)
	}
	binary := "# vtk DataFile Version 3.0\ntitle\nBINARY\nDATASET UNSTRUCTURED_GRID\n"
	_, err = mesh.ReadMesh(strings.NewReader(binary))
	if err == nil || !strings.Contains(strings.ToLower(err.Error()), "binary") {
		t.Fatalf("binary error %v", err)
	}
}

func TestElementToElement(t *testing.T) {
	m := readFile(t, centerQuadMesh)
	tab, err := m.ElementToElement()
	if err != nil {
		t.Fatal(err)
	}
	if tab.Size() != 4 {
		t.Fatalf("table size %d", tab.Size())
	}
	want := [][]int{{1, 3}, {0, 2}, {1, 3}, {0, 2}}
	interior := 0
	for i, row := range want {
		if !reflect.DeepEqual(tab.Row(i), row) {
			t.Fatalf("element %d neighbors %v, want %v", i, tab.Row(i), row)
		}
		interior += len(row)
	}
	// Four interior edges, each shared by two elements.
	if interior != 8 {
		t.Fatalf("neighbor entries %d", interior)
	}

	pair := readString(t, `
MFEM mesh v1.0
dimension
3
elements
2
1 4 0 1 2 3
1 4 0 2 1 4
vertices
5
3
0 0 0
1 0 0
0 1 0
0 0 1
1 1 1
`)
	tab, err = pair.ElementToElement()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(tab.Row(0), []int{1}) || !reflect.DeepEqual(tab.Row(1), []int{0}) {
		t.Fatalf("tet neighbors %v %v", tab.Row(0), tab.Row(1))
	}
}

func elemCoords(m *mesh.Mesh, i int) [][3]float64 {
	ev := m.ElemVerts[i]
	out := make([][3]float64, len(ev))
	for k, id := range ev {
		out[k] = m.Vertices[id]
	}
	return out
}

func expect3(t *testing.T, m *mesh.Mesh, i int, pts [][3]float64) {
	t.Helper()
	got := elemCoords(m, i)
	if len(got) != len(pts) {
		t.Fatalf("elem %d has %d vertices", i, len(got))
	}
	for k, p := range pts {
		if !near(got[k], p[0], p[1], p[2]) {
			t.Fatalf("elem %d vert %d got %v want %v", i, k, got[k], p)
		}
	}
}

func countNear(m *mesh.Mesh, x, y, z float64) int {
	n := 0
	for _, v := range m.Vertices {
		if near(v, x, y, z) {
			n++
		}
	}
	return n
}

func tetVolume(p [][3]float64) float64 {
	ax, ay, az := p[1][0]-p[0][0], p[1][1]-p[0][1], p[1][2]-p[0][2]
	bx, by, bz := p[2][0]-p[0][0], p[2][1]-p[0][1], p[2][2]-p[0][2]
	cx, cy, cz := p[3][0]-p[0][0], p[3][1]-p[0][1], p[3][2]-p[0][2]
	return (ax*(by*cz-bz*cy) - ay*(bx*cz-bz*cx) + az*(bx*cy-by*cx)) / 6
}

func hexVolume(p [][3]float64) float64 {
	ax, ay, az := p[1][0]-p[0][0], p[1][1]-p[0][1], p[1][2]-p[0][2]
	bx, by, bz := p[3][0]-p[0][0], p[3][1]-p[0][1], p[3][2]-p[0][2]
	cx, cy, cz := p[4][0]-p[0][0], p[4][1]-p[0][1], p[4][2]-p[0][2]
	return ax*(by*cz-bz*cy) - ay*(bx*cz-bz*cx) + az*(bx*cy-by*cx)
}

func signedTetVolume(m *mesh.Mesh) float64 {
	sum := 0.0
	for i := range m.ElemVerts {
		sum += tetVolume(elemCoords(m, i))
	}
	return sum
}

func signedHexVolume(m *mesh.Mesh) float64 {
	sum := 0.0
	for i := range m.ElemVerts {
		sum += hexVolume(elemCoords(m, i))
	}
	return sum
}
