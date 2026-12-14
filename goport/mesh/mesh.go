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

// Package mesh reads MFEM mesh v1.0 and refines triangles and quadrilaterals.
// Signatures are fixed by docs/ARCHITECTURE.md.
package mesh

import (
	"fmt"
	"io"
)

// Ready is true once this package implements the contract.
var Ready bool

// Geom matches MFEM Geometry::Type.
type Geom int

const (
	Invalid     Geom = -1
	Point       Geom = 0
	Segment     Geom = 1
	Triangle    Geom = 2
	Square      Geom = 3
	Tetrahedron Geom = 4
	Cube        Geom = 5
)

// Mesh is a conforming serial mesh.
type Mesh struct {
	Dim      int
	Vertices [][3]float64

	ElemGeom  []Geom
	ElemAttr  []int
	ElemVerts [][]int

	BdrGeom  []Geom
	BdrAttr  []int
	BdrVerts [][]int
}

func ReadMesh(r io.Reader) (*Mesh, error) {
	return nil, stubErr("ReadMesh")
}

func ReadMeshFile(path string) (*Mesh, error) {
	return nil, stubErr("ReadMeshFile")
}

func (m *Mesh) Write(w io.Writer) error { return stubErr("Write") }

func (m *Mesh) Dimension() int {
	if m == nil {
		return 0
	}
	return m.Dim
}

func (m *Mesh) NE() int { return len(m.ElemVerts) }

func (m *Mesh) NV() int { return len(m.Vertices) }

func (m *Mesh) NBE() int { return len(m.BdrVerts) }

func (m *Mesh) BdrAttributes() []int {
	stub("BdrAttributes")
	return nil
}

func (m *Mesh) MaxBdrAttribute() int {
	stub("MaxBdrAttribute")
	return 0
}

func (m *Mesh) MarkExternalBoundaries(marker []int) {
	stub("MarkExternalBoundaries")
}

func (m *Mesh) UniformRefinement() error { return stubErr("UniformRefinement") }

func stub(name string) {
	if Ready {
		return
	}
	panic(fmt.Sprintf("goport/mesh: %s is still a contract stub", name))
}

func stubErr(name string) error {
	if Ready {
		return nil
	}
	return fmt.Errorf("goport/mesh: %s is still a contract stub", name)
}
