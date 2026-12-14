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
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"mfem.org/goport/mesh"
)

func readNC(t *testing.T, path string) *mesh.NCMesh {
	t.Helper()
	m, err := mesh.ReadNCMeshFile(path)
	if err != nil {
		t.Fatalf("ReadNCMeshFile(%s): %v", path, err)
	}
	return m
}

func TestAMRQuadHangingNodes(t *testing.T) {
	m := readNC(t, "../../data/amr-quad.mesh")
	if m.NumElements() <= 0 {
		t.Fatalf("element count %d", m.NumElements())
	}
	if len(m.Hanging) == 0 {
		t.Fatal("expected at least one hanging constraint")
	}
	if m.Dim != 2 || m.SpaceDim != 2 {
		t.Fatalf("dim %d space %d", m.Dim, m.SpaceDim)
	}
	if m.NumElements() != 37 || m.NumLeaves() != 28 {
		t.Fatalf("elements %d leaves %d", m.NumElements(), m.NumLeaves())
	}
	if len(m.Boundary) != 16 || len(m.VertexParents) != 37 || len(m.Coordinates) != 4 {
		t.Fatalf("boundary %d parents %d coords %d", len(m.Boundary), len(m.VertexParents), len(m.Coordinates))
	}
	wantHang := []int{22, 25, 27, 28, 31, 32, 35, 36}
	if !reflect.DeepEqual(m.HangingVertices(), wantHang) {
		t.Fatalf("hanging vertices %v", m.HangingVertices())
	}
	// Vertex 22 is the midpoint of leaf edge (10, 21).
	if m.Hanging[0].Vertex != 22 || m.Hanging[0].P1 != 10 || m.Hanging[0].P2 != 21 || m.Hanging[0].Scale != 0.5 {
		t.Fatalf("first hanging %+v", m.Hanging[0])
	}
	if m.VertexParents[0] != (mesh.VertexParent{Vertex: 4, P1: 0, P2: 1, Scale: 0.5}) {
		t.Fatalf("first vertex parent %+v", m.VertexParents[0])
	}
	root := m.Elements[0]
	if root.Rank != -1 || root.Attr != 1 || root.Geom != mesh.Square || root.RefType != 3 {
		t.Fatalf("root element %+v", root)
	}
	if !reflect.DeepEqual(root.Children, []int{1, 10, 19, 28}) {
		t.Fatalf("root children %v", root.Children)
	}
	leaf := m.Elements[2]
	if !leaf.IsLeaf() || !reflect.DeepEqual(leaf.Nodes, []int{0, 9, 21, 12}) {
		t.Fatalf("leaf 2 %+v", leaf)
	}
	if m.Coordinates[0] != ([3]float64{0, 0, 0}) || m.Coordinates[3] != ([3]float64{1, 1, 0}) {
		t.Fatalf("coordinates %v", m.Coordinates)
	}
	if m.Boundary[0].Attr != 1 || m.Boundary[0].Geom != mesh.Segment || !reflect.DeepEqual(m.Boundary[0].Nodes, []int{0, 9}) {
		t.Fatalf("boundary 0 %+v", m.Boundary[0])
	}
}

func TestNCMeshAMRSections(t *testing.T) {
	cases := []struct {
		path                                   string
		ne, leaves, bdr, parents, hang, coords int
		root                                   int
	}{
		{"../../data/amr-hex.mesh", 137, 120, 96, 215, 48, 8, 0},
		{"../../data/beam-quad-amr.mesh", 20, 17, 25, 14, 3, 18, 8},
		{"../../data/fichera-amr.mesh", 647, 522, 300, 845, 312, 26, 7},
	}
	for _, tc := range cases {
		t.Run(filepath.Base(tc.path), func(t *testing.T) {
			m := readNC(t, tc.path)
			if m.NumElements() <= 0 || len(m.Hanging) == 0 {
				t.Fatalf("elements %d hanging %d", m.NumElements(), len(m.Hanging))
			}
			if m.NumElements() != tc.ne || m.NumLeaves() != tc.leaves || len(m.Boundary) != tc.bdr {
				t.Fatalf("elements %d leaves %d boundary %d", m.NumElements(), m.NumLeaves(), len(m.Boundary))
			}
			if len(m.VertexParents) != tc.parents || len(m.Hanging) != tc.hang || len(m.Coordinates) != tc.coords {
				t.Fatalf("parents %d hanging %d coords %d", len(m.VertexParents), len(m.Hanging), len(m.Coordinates))
			}
			if tc.root > 0 && len(m.RootState) != tc.root {
				t.Fatalf("root_state %d", len(m.RootState))
			}
		})
	}
}

func TestNCMeshConformingStar(t *testing.T) {
	_, err := mesh.ReadNCMeshFile("../../data/star.mesh")
	if !errors.Is(err, mesh.ErrConformingMesh) {
		t.Fatalf("star.mesh error %v", err)
	}
}

func TestNCMeshZeroHangingNodes(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "flat.mesh")
	body := `MFEM NC mesh v1.0

dimension
2

elements
1
0 1 3 0 0 1 2 3

coordinates
4
2
0 0
1 0
1 1
0 1

mfem_mesh_end
`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	m := readNC(t, path)
	if m.NumElements() != 1 || m.NumLeaves() != 1 {
		t.Fatalf("elements %d leaves %d", m.NumElements(), m.NumLeaves())
	}
	if len(m.VertexParents) != 0 || len(m.Hanging) != 0 || len(m.HangingVertices()) != 0 {
		t.Fatalf("parents %d hanging %v", len(m.VertexParents), m.HangingVertices())
	}
}

func TestNCMeshScaledHanging(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "scaled.mesh")
	body := `MFEM NC mesh v1.1

dimension
2

elements
2
0 1 3 0 0 1 2 3
0 1 3 0 0 4 1 5

vertex_parents
1
4 0 1 0.25

coordinates
6
2
0 0
1 0
1 1
0 1
0.5 0
0.25 0.5
`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	m := readNC(t, path)
	if m.NumElements() != 2 || len(m.Hanging) != 1 {
		t.Fatalf("elements %d hanging %d", m.NumElements(), len(m.Hanging))
	}
	got := m.Hanging[0]
	if got.Vertex != 4 || got.P1 != 0 || got.P2 != 1 || got.Scale != 0.25 {
		t.Fatalf("hanging %+v", got)
	}
}
