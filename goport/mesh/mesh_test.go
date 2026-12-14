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
	"bytes"
	"math"
	"os"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"mfem.org/goport/mesh"
)

const (
	starMesh       = "../../data/star.mesh"
	centerQuadMesh = "../testdata/center-quad.mesh"
)

func readFile(t *testing.T, path string) *mesh.Mesh {
	t.Helper()
	m, err := mesh.ReadMeshFile(path)
	if err != nil {
		t.Fatalf("ReadMeshFile(%s): %v", path, err)
	}
	return m
}

func readString(t *testing.T, src string) *mesh.Mesh {
	t.Helper()
	m, err := mesh.ReadMesh(strings.NewReader(src))
	if err != nil {
		t.Fatalf("ReadMesh: %v\n%s", err, src)
	}
	return m
}

func near(v [3]float64, x, y, z float64) bool {
	const tol = 1e-12
	return math.Abs(v[0]-x) <= tol && math.Abs(v[1]-y) <= tol && math.Abs(v[2]-z) <= tol
}

func expectElem(t *testing.T, m *mesh.Mesh, i int, g mesh.Geom, attr int, pts [][2]float64) {
	t.Helper()
	if m.ElemGeom[i] != g {
		t.Fatalf("elem %d geom %d, want %d", i, m.ElemGeom[i], g)
	}
	if m.ElemAttr[i] != attr {
		t.Fatalf("elem %d attr %d, want %d", i, m.ElemAttr[i], attr)
	}
	ev := m.ElemVerts[i]
	if len(ev) != len(pts) {
		t.Fatalf("elem %d has %d vertices, want %d", i, len(ev), len(pts))
	}
	for k, p := range pts {
		got := m.Vertices[ev[k]]
		if !near(got, p[0], p[1], 0) {
			t.Fatalf("elem %d vert %d: got %v want (%v,%v)", i, k, got, p[0], p[1])
		}
	}
}

func TestReady(t *testing.T) {
	if !mesh.Ready {
		t.Fatal("mesh.Ready is false")
	}
}

func TestStarMesh(t *testing.T) {
	m := readFile(t, starMesh)
	if m.Dimension() != 2 || m.NE() != 20 || m.NV() != 31 || m.NBE() != 20 {
		t.Fatalf("star: dim=%d NE=%d NV=%d NBE=%d", m.Dimension(), m.NE(), m.NV(), m.NBE())
	}
	if m.ElemGeom[0] != mesh.Square || m.ElemAttr[0] != 1 {
		t.Fatalf("first element geom %d attr %d", m.ElemGeom[0], m.ElemAttr[0])
	}
	if !reflect.DeepEqual(m.ElemVerts[0], []int{0, 11, 26, 14}) {
		t.Fatalf("vertex order changed: %v", m.ElemVerts[0])
	}
	for i, g := range m.BdrGeom {
		if g != mesh.Segment || len(m.BdrVerts[i]) != 2 {
			t.Fatalf("boundary %d geom %d verts %v", i, g, m.BdrVerts[i])
		}
	}
	orig := append([][3]float64(nil), m.Vertices...)
	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if m.NE() != 80 || m.NV() != 101 || m.NBE() != 40 {
		t.Fatalf("refined star: NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
	if m.NV() <= len(orig) {
		t.Fatalf("vertex count did not increase: %d", m.NV())
	}
	for i, v := range orig {
		if m.Vertices[i] != v {
			t.Fatalf("original vertex %d moved: %v -> %v", i, v, m.Vertices[i])
		}
	}
	for i, g := range m.ElemGeom {
		if g != mesh.Square || m.ElemAttr[i] != 1 {
			t.Fatalf("refined elem %d geom %d attr %d", i, g, m.ElemAttr[i])
		}
	}
	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if m.NE() != 320 || m.NV() != 361 || m.NBE() != 80 {
		t.Fatalf("second refine: NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
}

func TestCenterQuad(t *testing.T) {
	m := readFile(t, centerQuadMesh)
	if m.Dimension() != 2 || m.NE() != 4 || m.NV() != 5 || m.NBE() != 4 {
		t.Fatalf("center-quad: dim=%d NE=%d NV=%d NBE=%d", m.Dimension(), m.NE(), m.NV(), m.NBE())
	}
	if !reflect.DeepEqual(m.ElemVerts[0], []int{0, 1, 4}) {
		t.Fatalf("vertex order changed: %v", m.ElemVerts[0])
	}
	if !reflect.DeepEqual(m.BdrAttributes(), []int{1}) || m.MaxBdrAttribute() != 1 {
		t.Fatalf("attrs %v max %d", m.BdrAttributes(), m.MaxBdrAttribute())
	}
	marker := make([]int, m.MaxBdrAttribute())
	m.MarkExternalBoundaries(marker)
	if len(marker) != 1 || marker[0] != 1 {
		t.Fatalf("marker %v", marker)
	}

	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if m.NE() != 16 || m.NV() != 13 || m.NBE() != 8 {
		t.Fatalf("refined center-quad: NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
	// First parent triangle (0,0), (1,0), (0.5,0.5).
	expectElem(t, m, 0, mesh.Triangle, 1, [][2]float64{{0, 0}, {0.5, 0}, {0.25, 0.25}})
	expectElem(t, m, 1, mesh.Triangle, 1, [][2]float64{{0.5, 0}, {1, 0}, {0.75, 0.25}})
	expectElem(t, m, 2, mesh.Triangle, 1, [][2]float64{{0.25, 0.25}, {0.75, 0.25}, {0.5, 0.5}})
	expectElem(t, m, 3, mesh.Triangle, 1, [][2]float64{{0.5, 0}, {0.75, 0.25}, {0.25, 0.25}})
	if m.BdrVerts[0][1] != m.BdrVerts[1][0] {
		t.Fatal("boundary halves do not share a midpoint")
	}
	if m.ElemVerts[0][1] != m.BdrVerts[0][1] {
		t.Fatal("boundary midpoint is not the element edge midpoint")
	}
	if m.BdrAttr[0] != 1 || m.BdrAttr[1] != 1 {
		t.Fatalf("boundary attributes %d %d", m.BdrAttr[0], m.BdrAttr[1])
	}

	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if m.NE() != 64 || m.NV() != 41 || m.NBE() != 16 {
		t.Fatalf("second refine: NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
	// Middle child of the first triangle, refined once more.
	expectElem(t, m, 12, mesh.Triangle, 1, [][2]float64{{0.5, 0}, {0.625, 0.125}, {0.375, 0.125}})
}

func TestWriteReadRoundTrip(t *testing.T) {
	for _, path := range []string{starMesh, centerQuadMesh, "../../data/diag-segment-3d.mesh"} {
		t.Run(path, func(t *testing.T) {
			m := readFile(t, path)
			var buf bytes.Buffer
			if err := m.Write(&buf); err != nil {
				t.Fatal(err)
			}
			text := buf.String()
			if !strings.HasPrefix(text, "MFEM mesh v1.0\n") {
				t.Fatalf("header %q", text[:min(40, len(text))])
			}
			got, err := mesh.ReadMesh(&buf)
			if err != nil {
				t.Fatal(err)
			}
			if got.NE() != m.NE() || got.NV() != m.NV() || got.Dimension() != m.Dimension() {
				t.Fatalf("got NE=%d NV=%d dim=%d, want NE=%d NV=%d dim=%d", got.NE(), got.NV(), got.Dimension(), m.NE(), m.NV(), m.Dimension())
			}
			if len(got.Vertices) == 0 {
				t.Fatal("no vertices")
			}
			for c := 0; c < 3; c++ {
				if math.Abs(got.Vertices[0][c]-m.Vertices[0][c]) > 1e-12 {
					t.Fatalf("vertex 0: got %v want %v", got.Vertices[0], m.Vertices[0])
				}
			}
			for i := range m.Vertices {
				for c := 0; c < 3; c++ {
					if math.Abs(got.Vertices[i][c]-m.Vertices[i][c]) > 1e-12 {
						t.Fatalf("vertex %d: got %v want %v", i, got.Vertices[i], m.Vertices[i])
					}
				}
			}
		})
	}
}

func TestWritePrecisionAndSpaceDim(t *testing.T) {
	m := &mesh.Mesh{
		Dim:      2,
		Vertices: [][3]float64{{math.Pi, math.E, 0}, {1, 0, 0}, {0, 1, 0}},
		ElemGeom: []mesh.Geom{mesh.Triangle},
		ElemAttr: []int{1},
		ElemVerts: [][]int{
			{0, 1, 2},
		},
	}
	var buf bytes.Buffer
	if err := m.Write(&buf); err != nil {
		t.Fatal(err)
	}
	want := strconv.FormatFloat(math.Pi, 'g', 16, 64)
	if !strings.Contains(buf.String(), want) {
		t.Fatalf("output missing FormatFloat pi %q:\n%s", want, buf.String())
	}
	got, err := mesh.ReadMesh(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got.Vertices[0][0]-math.Pi) > 1e-12 || math.Abs(got.Vertices[0][1]-math.E) > 1e-12 {
		t.Fatalf("round trip %v", got.Vertices[0])
	}

	flat := readString(t, `
MFEM mesh v1.0
dimension
2
elements
1
1 2 0 1 2
vertices
3
3
0 0 0
1 0 0
0 1 0
`)
	buf.Reset()
	if err := flat.Write(&buf); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), "\nvertices\n3\n3\n") {
		t.Fatalf("coordinate dimension dropped:\n%s", buf.String())
	}
}

func TestSquareRefinement(t *testing.T) {
	m := readString(t, `
MFEM mesh v1.0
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
`)
	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if m.NE() != 4 || m.NV() != 9 || m.NBE() != 8 {
		t.Fatalf("NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
	expectElem(t, m, 0, mesh.Square, 1, [][2]float64{{0, 0}, {0.5, 0}, {0.5, 0.5}, {0, 0.5}})
	expectElem(t, m, 1, mesh.Square, 1, [][2]float64{{1, 0}, {1, 0.5}, {0.5, 0.5}, {0.5, 0}})
	expectElem(t, m, 2, mesh.Square, 1, [][2]float64{{1, 1}, {0.5, 1}, {0.5, 0.5}, {1, 0.5}})
	expectElem(t, m, 3, mesh.Square, 1, [][2]float64{{0, 1}, {0, 0.5}, {0.5, 0.5}, {0.5, 1}})
	if m.BdrVerts[0][1] != m.BdrVerts[1][0] || m.ElemVerts[0][1] != m.BdrVerts[0][1] {
		t.Fatal("square edge midpoint is not shared with the boundary")
	}
	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if m.NE() != 16 || m.NBE() != 16 || m.NV() <= 9 {
		t.Fatalf("second square refine NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
}

func TestSharedEdgeAndReversedBoundary(t *testing.T) {
	m := readString(t, `
MFEM mesh v1.0
dimension
2
elements
2
1 3 0 1 2 3
1 3 1 4 5 2
boundary
1
4 1 2 1
vertices
6
2
0 0
1 0
1 1
0 1
2 0
2 1
`)
	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	// 6 corners + 7 edges + 2 centers. The shared edge and the reversed
	// boundary segment contribute one midpoint.
	if m.NE() != 8 || m.NV() != 15 || m.NBE() != 2 {
		t.Fatalf("NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
	if m.BdrAttr[0] != 4 || m.BdrAttr[1] != 4 {
		t.Fatalf("boundary attr %v", m.BdrAttr)
	}
	if m.BdrVerts[0][1] != m.BdrVerts[1][0] {
		t.Fatal("reversed boundary did not reuse one midpoint")
	}
	mid := m.BdrVerts[0][1]
	if !near(m.Vertices[mid], 1, 0.5, 0) {
		t.Fatalf("shared midpoint %v", m.Vertices[mid])
	}
	used := func(from, to int) bool {
		for i := from; i < to; i++ {
			for _, id := range m.ElemVerts[i] {
				if id == mid {
					return true
				}
			}
		}
		return false
	}
	if !used(0, 4) || !used(4, 8) {
		t.Fatal("midpoint is not used by both quads")
	}
	count := 0
	for _, v := range m.Vertices {
		if near(v, 1, 0.5, 0) {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("found %d vertices at the shared midpoint", count)
	}
}

func TestMixedStarRefinement(t *testing.T) {
	m := readFile(t, "../../data/star-mixed.mesh")
	if m.NE() != 30 || m.NV() != 31 || m.NBE() != 20 {
		t.Fatalf("star-mixed NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if m.NE() != 120 || m.NV() != 101 || m.NBE() != 40 {
		t.Fatalf("refined mixed NE=%d NV=%d NBE=%d", m.NE(), m.NV(), m.NBE())
	}
}

func TestRefineRejectsOtherGeometries(t *testing.T) {
	wedge := readFile(t, "../../data/beam-wedge.mesh")
	if wedge.Dimension() != 3 || wedge.NE() != 8 || wedge.ElemGeom[0] != mesh.Wedge {
		t.Fatalf("beam-wedge dim=%d NE=%d geom=%s", wedge.Dimension(), wedge.NE(), wedge.ElemGeom[0])
	}
	if err := wedge.UniformRefinement(); err == nil || !strings.Contains(strings.ToLower(err.Error()), "wedge") {
		t.Fatalf("wedge refinement error %v", err)
	}
	if wedge.NE() != 8 {
		t.Fatalf("failed refinement mutated the mesh: NE=%d", wedge.NE())
	}

	pyr := readFile(t, "../../data/equilateral-pyramid.mesh")
	if pyr.NE() != 1 || pyr.NV() != 5 || pyr.ElemGeom[0] != mesh.Pyramid {
		t.Fatalf("pyramid NE=%d NV=%d geom=%s", pyr.NE(), pyr.NV(), pyr.ElemGeom[0])
	}
	if err := pyr.UniformRefinement(); err == nil || !strings.Contains(strings.ToLower(err.Error()), "pyramid") {
		t.Fatalf("pyramid refinement error %v", err)
	}
	if pyr.NE() != 1 || pyr.NV() != 5 {
		t.Fatalf("failed refinement mutated the mesh: NE=%d NV=%d", pyr.NE(), pyr.NV())
	}

	mixed := readFile(t, "../../data/fichera-mixed.mesh")
	ne, nv := mixed.NE(), mixed.NV()
	if err := mixed.UniformRefinement(); err == nil || !strings.Contains(strings.ToLower(err.Error()), "wedge") {
		t.Fatalf("mixed mesh refinement error %v", err)
	}
	if mixed.NE() != ne || mixed.NV() != nv {
		t.Fatal("failed refinement mutated the mixed mesh")
	}

	badBdr := readString(t, `
MFEM mesh v1.0
dimension
2
elements
1
1 2 0 1 2
boundary
1
1 3 0 1 2 3
vertices
4
2
0 0
1 0
0 1
1 1
`)
	if err := badBdr.UniformRefinement(); err == nil {
		t.Fatal("expected non-segment boundary to fail")
	}
	if badBdr.NE() != 1 || badBdr.NV() != 4 {
		t.Fatal("failed refinement mutated the mesh")
	}
}

func TestBoundaryAttributes(t *testing.T) {
	m := readFile(t, "../../data/diag-segment-3d.mesh")
	if m.Dimension() != 1 || m.NV() != 5 || m.NBE() != 2 {
		t.Fatalf("diag dim=%d NV=%d NBE=%d", m.Dimension(), m.NV(), m.NBE())
	}
	if !near(m.Vertices[4], 1, 1, 1) {
		t.Fatalf("vertex 4 %v", m.Vertices[4])
	}
	if !reflect.DeepEqual(m.BdrAttributes(), []int{1, 2}) || m.MaxBdrAttribute() != 2 {
		t.Fatalf("attrs %v max %d", m.BdrAttributes(), m.MaxBdrAttribute())
	}
	marker := []int{7, 0}
	m.MarkExternalBoundaries(marker)
	if !reflect.DeepEqual(marker, []int{1, 1}) {
		t.Fatalf("marker %v", marker)
	}
	if err := m.UniformRefinement(); err == nil {
		t.Fatal("expected segment mesh refinement to fail")
	}

	none := readString(t, `
MFEM mesh v1.0
dimension
2
elements
1
1 2 0 1 2
vertices
3
2
0 0
1 0
0 1
`)
	if none.NBE() != 0 || none.MaxBdrAttribute() != 0 || len(none.BdrAttributes()) != 0 {
		t.Fatalf("NBE=%d max=%d attrs=%v", none.NBE(), none.MaxBdrAttribute(), none.BdrAttributes())
	}
	none.MarkExternalBoundaries(nil)
	none.MarkExternalBoundaries([]int{})
	if err := none.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	if none.NE() != 4 || none.NV() != 6 || none.NBE() != 0 {
		t.Fatalf("refined lone triangle NE=%d NV=%d NBE=%d", none.NE(), none.NV(), none.NBE())
	}
}

func TestReadRejects(t *testing.T) {
	cases := []struct {
		name string
		src  string
		path string
		want string
	}{
		{name: "nodes file", path: "../../data/square-disc-p2.mesh", want: "nodes"},
		{name: "v1.3", path: "../../data/compass.mesh", want: "v1.3"},
		{name: "v1.1", src: "MFEM mesh v1.1\ndimension\n2\n", want: "v1.1"},
		{name: "nc", src: "MFEM NC mesh v1.0\n", want: "header"},
		{name: "inline", src: "MFEM INLINE mesh v1.0\n", want: "type"},
		{name: "nurbs header", src: "MFEM NURBS mesh v1.0\n", want: "dimension"},
		{name: "nurbs section", src: "MFEM mesh v1.0\ndimension\n2\nelements\n1\n1 2 0 1 2\nvertices\n3\n2\n0 0\n1 0\n0 1\nnurbs\n1\n", want: "NURBS"},
		{name: "nodes keyword", src: "MFEM mesh v1.0\ndimension\n2\nelements\n0\nvertices\n1\nnodes\n", want: "nodes"},
		{name: "bad geom", src: "MFEM mesh v1.0\ndimension\n2\nelements\n1\n1 8 0 1 2 3 4 5\nvertices\n6\n2\n0 0\n1 0\n0 1\n1 1\n2 0\n2 1\n", want: "geometry"},
		{name: "short element", src: "MFEM mesh v1.0\ndimension\n2\nelements\n1\n1 2 0 1\nvertices\n3\n2\n0 0\n1 0\n0 1\n", want: "vertices"},
		{name: "vertex range", src: "MFEM mesh v1.0\ndimension\n2\nelements\n1\n1 2 0 1 9\nvertices\n3\n2\n0 0\n1 0\n0 1\n", want: "vertex"},
		{name: "section order", src: "MFEM mesh v1.0\nvertices\n0\n2\n", want: "dimension"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var err error
			if tc.path != "" {
				_, err = mesh.ReadMeshFile(tc.path)
			} else {
				_, err = mesh.ReadMesh(strings.NewReader(tc.src))
			}
			if err == nil {
				t.Fatal("expected an error")
			}
			if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.want)) {
				t.Fatalf("error %q does not contain %q", err, tc.want)
			}
		})
	}
	if _, err := mesh.ReadMesh(nil); err == nil {
		t.Fatal("nil reader")
	}
	if _, err := mesh.ReadMeshFile("no-such-mesh.mesh"); err == nil {
		t.Fatal("missing file")
	}
}

func TestReadV12AndMissingBoundary(t *testing.T) {
	m := readString(t, `
MFEM mesh v1.2

# a comment between sections

dimension
2

elements
1
1 2 0 1 2

vertices
3
2
0 0
1 0
0 0.5

mfem_mesh_end
`)
	if m.NE() != 1 || m.NV() != 3 || m.NBE() != 0 || m.Dimension() != 2 {
		t.Fatalf("v1.2 NE=%d NV=%d NBE=%d dim=%d", m.NE(), m.NV(), m.NBE(), m.Dimension())
	}
	if err := m.UniformRefinement(); err != nil {
		t.Fatal(err)
	}
	expectElem(t, m, 0, mesh.Triangle, 1, [][2]float64{{0, 0}, {0.5, 0}, {0, 0.25}})
	expectElem(t, m, 1, mesh.Triangle, 1, [][2]float64{{0.5, 0}, {1, 0}, {0.5, 0.25}})
	expectElem(t, m, 2, mesh.Triangle, 1, [][2]float64{{0, 0.25}, {0.5, 0.25}, {0, 0.5}})
	expectElem(t, m, 3, mesh.Triangle, 1, [][2]float64{{0.5, 0}, {0.5, 0.25}, {0, 0.25}})
	if m.NV() != 6 {
		t.Fatalf("NV=%d", m.NV())
	}
}

func TestMarkerLength(t *testing.T) {
	m := readFile(t, centerQuadMesh)
	panicked := false
	func() {
		defer func() {
			if recover() != nil {
				panicked = true
			}
		}()
		m.MarkExternalBoundaries([]int{0, 0})
	}()
	if !panicked {
		t.Fatal("expected a panic when marker length differs from MaxBdrAttribute")
	}
}

func TestNURBSSquareAndSegment(t *testing.T) {
	square := readFile(t, "../../data/square-nurbs.mesh")
	if square.Dimension() != 2 || square.PatchCount() != 1 || square.ControlPointCount() != 4 {
		t.Fatalf("square dim=%d patches=%d cps=%d", square.Dimension(), square.PatchCount(), square.ControlPointCount())
	}
	if square.NE() == 0 || square.ControlPointCount() == 0 || square.NV() != 4 || square.NBE() != 4 {
		t.Fatalf("square NE=%d cps=%d NV=%d NBE=%d", square.NE(), square.ControlPointCount(), square.NV(), square.NBE())
	}
	if square.ElemGeom[0] != mesh.Square || !reflect.DeepEqual(square.ElemVerts[0], []int{0, 1, 2, 3}) {
		t.Fatalf("square patch %s %v", square.ElemGeom[0], square.ElemVerts[0])
	}
	wantPt := [][3]float64{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}
	for i, want := range wantPt {
		if !near(square.ControlPoint(i), want[0], want[1], want[2]) || !near(square.Vertices[i], want[0], want[1], want[2]) {
			t.Fatalf("square point %d control %v vertex %v", i, square.ControlPoint(i), square.Vertices[i])
		}
	}
	if err := square.UniformRefinement(); err == nil || !strings.Contains(err.Error(), "NURBS") {
		t.Fatalf("refinement err %v", err)
	}
	if square.NE() != 1 {
		t.Fatalf("refinement changed the patch count to %d", square.NE())
	}
	if err := square.Write(&bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "NURBS") {
		t.Fatalf("write err %v", err)
	}

	raw, err := os.ReadFile("../../data/square-nurbs.mesh")
	if err != nil {
		t.Fatal(err)
	}
	viaRead, err := mesh.ReadNURBS(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	if viaRead.Dimension() != 2 || viaRead.PatchCount() != 1 || viaRead.ControlPointCount() != 4 {
		t.Fatalf("ReadNURBS dim=%d patches=%d cps=%d", viaRead.Dimension(), viaRead.PatchCount(), viaRead.ControlPointCount())
	}

	seg := readFile(t, "../../data/segment-nurbs.mesh")
	if seg.Dimension() != 1 || seg.PatchCount() != 1 || seg.ControlPointCount() != 2 || seg.NE() == 0 {
		t.Fatalf("segment dim=%d patches=%d cps=%d NE=%d", seg.Dimension(), seg.PatchCount(), seg.ControlPointCount(), seg.NE())
	}
	if seg.ElemGeom[0] != mesh.Segment || seg.NV() != 2 || seg.NBE() != 2 {
		t.Fatalf("segment geom %s NV=%d NBE=%d", seg.ElemGeom[0], seg.NV(), seg.NBE())
	}
	if !near(seg.ControlPoint(0), 0, 0, 0) || !near(seg.ControlPoint(1), 1, 0, 0) {
		t.Fatalf("segment controls %v %v", seg.ControlPoint(0), seg.ControlPoint(1))
	}

	star := readFile(t, starMesh)
	center := readFile(t, centerQuadMesh)
	if star.PatchCount() != 0 || star.ControlPointCount() != 0 || star.Dimension() != 2 {
		t.Fatalf("star dim=%d patches=%d cps=%d", star.Dimension(), star.PatchCount(), star.ControlPointCount())
	}
	if center.Dimension() != 2 || center.NE() != 4 || center.NV() != 5 || center.PatchCount() != 0 || center.ControlPointCount() != 0 {
		t.Fatalf("center-quad dim=%d NE=%d NV=%d patches=%d cps=%d", center.Dimension(), center.NE(), center.NV(), center.PatchCount(), center.ControlPointCount())
	}
}

func TestNURBSCounts(t *testing.T) {
	cases := []struct {
		path             string
		dim, patches, cp int
		nv               int
	}{
		{"../../data/cube-nurbs.mesh", 3, 1, 8, 8},
		{"../../data/beam-quad-nurbs.mesh", 2, 2, 18, 6},
		{"../../data/square-disc-nurbs.mesh", 2, 4, 24, 8},
		{"../../data/nurbs-segments2d.mesh", 1, 3, 9, 6},
		{"../../data/nurbs-segments3d.mesh", 1, 3, 9, 6},
	}
	for _, tc := range cases {
		t.Run(tc.path, func(t *testing.T) {
			m := readFile(t, tc.path)
			if m.Dimension() != tc.dim || m.PatchCount() != tc.patches || m.ControlPointCount() != tc.cp || m.NV() != tc.nv || m.NE() == 0 {
				t.Fatalf("dim=%d patches=%d cps=%d nv=%d NE=%d", m.Dimension(), m.PatchCount(), m.ControlPointCount(), m.NV(), m.NE())
			}
		})
	}
	curved := readFile(t, "../../data/nurbs-segments3d.mesh")
	if !near(curved.ControlPoint(0), 0, 0, 0.01) || !near(curved.Vertices[1], 1, 1, 1.01) {
		t.Fatalf("controls %v vertex %v", curved.ControlPoint(0), curved.Vertices[1])
	}
	if curved.ControlPointCount() <= curved.NV() {
		t.Fatal("expected interior control points")
	}

	for _, path := range []string{
		"../../data/disc-nurbs.mesh",
		"../../data/pipe-nurbs.mesh",
		"../../data/pipe-nurbs-2d.mesh",
		"../../data/ball-nurbs.mesh",
		"../../data/beam-hex-nurbs.mesh",
	} {
		t.Run(path, func(t *testing.T) {
			m := readFile(t, path)
			if m.Dimension() < 1 || m.PatchCount() == 0 || m.ControlPointCount() == 0 || m.NE() == 0 || m.ControlPointCount() < m.NV() {
				t.Fatalf("dim=%d patches=%d cps=%d nv=%d NE=%d", m.Dimension(), m.PatchCount(), m.ControlPointCount(), m.NV(), m.NE())
			}
		})
	}
}

func TestNURBSIrregular(t *testing.T) {
	files := []struct {
		path, want string
	}{
		{"../../data/square-nurbs-pw.mesh", "v1.1"},
		{"../../data/beam-quad-nurbs-sf.mesh", "v1.1"},
		{"../../data/pipe-nurbs-log.mesh", "v1.1"},
		{"../../data/nc3-nurbs.mesh", "NC-patch"},
		{"../../data/nc-nurbs3d.mesh", "NC-patch"},
		{"../../data/square-disc-nurbs-patch.mesh", "patches"},
		{"../../data/nurbs-segments2d-patches.mesh", "patches"},
	}
	for _, tc := range files {
		t.Run(tc.path, func(t *testing.T) {
			_, err := mesh.ReadMeshFile(tc.path)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err %v", err)
			}
		})
	}

	src := `
MFEM NURBS mesh v1.0
dimension
2
elements
1
1 3 0 1 2 3
boundary
4
1 1 0 1
1 1 2 3
1 1 3 0
1 1 1 2
edges
4
0 0 1
0 3 2
1 0 3
1 1 2
vertices
4
knotvectors
2
1 2 0 1 0 1
1 2 0 0 1 1
weights
1
1
1
1
FiniteElementSpace
FiniteElementCollection: NURBS1
VDim: 2
Ordering: 1
0 0
1 0
1 1
0 1
`
	if _, err := mesh.ReadMesh(strings.NewReader(src)); err == nil || !strings.Contains(err.Error(), "nondecreasing") {
		t.Fatalf("decreasing knots: %v", err)
	}

	short := strings.Replace(src, "1 2 0 1 0 1", "1 2 0 0 1 1", 1)
	short = strings.Replace(short, "weights\n1\n1\n1\n1\n", "weights\n1\n1\n", 1)
	if _, err := mesh.ReadMesh(strings.NewReader(short)); err == nil || !strings.Contains(err.Error(), "weight") {
		t.Fatalf("short weights: %v", err)
	}

	mismatch := strings.Replace(short, "weights\n1\n1\n", "weights\n1\n1\n1\n1\n", 1)
	mismatch = strings.Replace(mismatch, "0 3 2", "1 3 2", 1)
	if _, err := mesh.ReadMesh(strings.NewReader(mismatch)); err == nil || !strings.Contains(strings.ToLower(err.Error()), "knotvector") {
		t.Fatalf("inconsistent edges: %v", err)
	}

	byNodes := strings.Replace(mismatch, "1 3 2", "0 3 2", 1)
	byNodes = strings.Replace(byNodes, "Ordering: 1\n0 0\n1 0\n1 1\n0 1\n", "Ordering: 0\n0 1 1 0\n0 0 1 1\n", 1)
	m, err := mesh.ReadNURBS(strings.NewReader(byNodes))
	if err != nil {
		t.Fatal(err)
	}
	if m.Dimension() != 2 || m.ControlPointCount() != 4 || !near(m.ControlPoint(2), 1, 1, 0) {
		t.Fatalf("byNODES dim=%d cps=%d p2=%v", m.Dimension(), m.ControlPointCount(), m.ControlPoint(2))
	}

	unit := strings.Replace(byNodes, "Ordering: 0\n0 1 1 0\n0 0 1 1\n", "Ordering: 1\n0 0\n1 0\n1 1\n0 1\n", 1)
	unit = strings.Replace(unit, "weights\n1\n1\n1\n1\n", "unitweights\n", 1)
	m, err = mesh.ReadMesh(strings.NewReader(unit))
	if err != nil {
		t.Fatal(err)
	}
	if m.PatchCount() != 1 || m.ControlPointCount() != 4 || !near(m.ControlPoint(3), 0, 1, 0) {
		t.Fatalf("unitweights patches=%d cps=%d p3=%v", m.PatchCount(), m.ControlPointCount(), m.ControlPoint(3))
	}

	if _, err := mesh.ReadNURBS(nil); err == nil {
		t.Fatal("nil reader")
	}
	if _, err := mesh.ReadNURBS(strings.NewReader("MFEM mesh v1.0\n")); err == nil {
		t.Fatal("linear mesh")
	}
}
