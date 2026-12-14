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

package mesh

import (
	"fmt"
	"strconv"
	"strings"
)

// readInline builds a Cartesian mesh from an "MFEM INLINE mesh v1.0" file.
// Quad and hex elements follow NCMesh::GridSfcOrdering2D and GridSfcOrdering3D
// (mesh/ncmesh.cpp), the same order Mesh::ReadInlineMesh requests from Make2D
// and Make3D. Vertex coordinates stay in the x-then-y-then-z loop. Triangles,
// tetrahedra, wedges, and pyramids stay in lexicographic cell order.
func readInline(text string) (*Mesh, error) {
	lines := strings.Split(text, "\n")
	seenHeader := false
	typeName := ""
	nx, ny, nz := -1, -1, -1
	sx, sy, sz := -1.0, -1.0, -1.0
	for _, line := range lines {
		s := strings.TrimSpace(line)
		if s == "" || s[0] == '#' {
			continue
		}
		if !seenHeader {
			if s != "MFEM INLINE mesh v1.0" {
				return nil, fmt.Errorf("mesh: unsupported inline mesh header %q", s)
			}
			seenHeader = true
			continue
		}
		if strings.HasSuffix(s, ";") {
			s = strings.TrimSpace(strings.TrimSuffix(s, ";"))
		}
		eq := strings.IndexByte(s, '=')
		if eq < 0 {
			return nil, fmt.Errorf("mesh: inline mesh expected '=' after keyword in %q", s)
		}
		name := strings.TrimSpace(s[:eq])
		val := strings.TrimSpace(s[eq+1:])
		if strings.HasSuffix(val, ";") {
			val = strings.TrimSpace(strings.TrimSuffix(val, ";"))
		}
		switch name {
		case "type":
			typeName = val
		case "nx", "ny", "nz":
			n, err := strconv.Atoi(val)
			if err != nil {
				return nil, fmt.Errorf("mesh: inline mesh: invalid %s %q", name, val)
			}
			switch name {
			case "nx":
				nx = n
			case "ny":
				ny = n
			case "nz":
				nz = n
			}
		case "sx", "sy", "sz":
			x, err := strconv.ParseFloat(val, 64)
			if err != nil {
				return nil, fmt.Errorf("mesh: inline mesh: invalid %s %q", name, val)
			}
			switch name {
			case "sx":
				sx = x
			case "sy":
				sy = x
			case "sz":
				sz = x
			}
		default:
			return nil, fmt.Errorf("mesh: unrecognized inline mesh keyword %q", name)
		}
	}
	if !seenHeader {
		return nil, fmt.Errorf("mesh: inline mesh requires an element type")
	}
	if typeName == "" {
		return nil, fmt.Errorf("mesh: inline mesh requires an element type")
	}
	m, err := buildInline(typeName, nx, ny, nz, sx, sy, sz)
	if err != nil {
		return nil, err
	}
	if err := m.checkVertexRefs(); err != nil {
		return nil, err
	}
	return m, nil
}

func buildInline(typeName string, nx, ny, nz int, sx, sy, sz float64) (*Mesh, error) {
	switch typeName {
	case "segment":
		if nx <= 0 || sx <= 0 {
			return nil, fmt.Errorf("mesh: invalid 1D inline mesh nx=%d sx=%v", nx, sx)
		}
		return makeInline1D(nx, sx), nil
	case "tri", "quad":
		if nx <= 0 || ny <= 0 || sx <= 0 || sy <= 0 {
			return nil, fmt.Errorf("mesh: invalid 2D inline mesh nx=%d ny=%d sx=%v sy=%v", nx, ny, sx, sy)
		}
		return makeInline2D(nx, ny, typeName, sx, sy), nil
	case "tet", "hex", "wedge", "pyramid":
		if nx <= 0 || ny <= 0 || nz <= 0 || sx <= 0 || sy <= 0 || sz <= 0 {
			return nil, fmt.Errorf("mesh: invalid 3D inline mesh nx=%d ny=%d nz=%d sx=%v sy=%v sz=%v", nx, ny, nz, sx, sy, sz)
		}
		return makeInline3D(nx, ny, nz, typeName, sx, sy, sz), nil
	default:
		return nil, fmt.Errorf("mesh: unrecognized inline element type %q", typeName)
	}
}

func (m *Mesh) addElem(g Geom, attr int, verts ...int) {
	m.ElemGeom = append(m.ElemGeom, g)
	m.ElemAttr = append(m.ElemAttr, attr)
	m.ElemVerts = append(m.ElemVerts, append([]int(nil), verts...))
}

func (m *Mesh) addBdr(g Geom, attr int, verts ...int) {
	m.BdrGeom = append(m.BdrGeom, g)
	m.BdrAttr = append(m.BdrAttr, attr)
	m.BdrVerts = append(m.BdrVerts, append([]int(nil), verts...))
}

func makeInline1D(n int, sx float64) *Mesh {
	m := &Mesh{Dim: 1, spaceDim: 1}
	fn := float64(n)
	for j := 0; j <= n; j++ {
		m.Vertices = append(m.Vertices, [3]float64{float64(j) / fn * sx, 0, 0})
	}
	for j := 0; j < n; j++ {
		m.addElem(Segment, 1, j, j+1)
	}
	m.addBdr(Point, 1, 0)
	m.addBdr(Point, 2, n)
	return m
}

func makeInline2D(nx, ny int, kind string, sx, sy float64) *Mesh {
	m := &Mesh{Dim: 2, spaceDim: 2}
	for j := 0; j <= ny; j++ {
		cy := float64(j) / float64(ny) * sy
		for i := 0; i <= nx; i++ {
			cx := float64(i) / float64(nx) * sx
			m.Vertices = append(m.Vertices, [3]float64{cx, cy, 0})
		}
	}
	// Mesh::Make2D vertex index for cell (i, j).
	at := func(i, j int) int { return i + j*(nx+1) }
	if kind == "tri" {
		for j := 0; j < ny; j++ {
			for i := 0; i < nx; i++ {
				m.addElem(Triangle, 1, at(i, j), at(i+1, j+1), at(i, j+1))
				m.addElem(Triangle, 1, at(i, j), at(i+1, j), at(i+1, j+1))
			}
		}
	} else {
		sfc := gridSfcOrdering2D(nx, ny)
		for k := 0; k < nx*ny; k++ {
			i := sfc[2*k]
			j := sfc[2*k+1]
			m.addElem(Square, 1, at(i, j), at(i+1, j), at(i+1, j+1), at(i, j+1))
		}
	}
	// bottom attr 1, top attr 3, left attr 4, right attr 2
	top := (nx + 1) * ny
	for i := 0; i < nx; i++ {
		m.addBdr(Segment, 1, i, i+1)
		m.addBdr(Segment, 3, top+i+1, top+i)
	}
	for j := 0; j < ny; j++ {
		m.addBdr(Segment, 4, (j+1)*(nx+1), j*(nx+1))
		m.addBdr(Segment, 2, j*(nx+1)+nx, (j+1)*(nx+1)+nx)
	}
	return m
}

func makeInline3D(nx, ny, nz int, kind string, sx, sy, sz float64) *Mesh {
	m := &Mesh{Dim: 3, spaceDim: 3}
	for z := 0; z <= nz; z++ {
		cz := float64(z) / float64(nz) * sz
		for y := 0; y <= ny; y++ {
			cy := float64(y) / float64(ny) * sy
			for x := 0; x <= nx; x++ {
				cx := float64(x) / float64(nx) * sx
				m.Vertices = append(m.Vertices, [3]float64{cx, cy, cz})
			}
		}
	}
	if kind == "pyramid" {
		for z := 0; z < nz; z++ {
			cz := (float64(z) + 0.5) / float64(nz) * sz
			for y := 0; y < ny; y++ {
				cy := (float64(y) + 0.5) / float64(ny) * sy
				for x := 0; x < nx; x++ {
					cx := (float64(x) + 0.5) / float64(nx) * sx
					m.Vertices = append(m.Vertices, [3]float64{cx, cy, cz})
				}
			}
		}
	}
	// VTX from Mesh::Make3D: (x)+((y)+(z)*(ny+1))*(nx+1).
	vtx := func(x, y, z int) int {
		return x + (y+z*(ny+1))*(nx+1)
	}
	if kind == "hex" {
		sfc := gridSfcOrdering3D(nx, ny, nz)
		for k := 0; k < nx*ny*nz; k++ {
			x := sfc[3*k]
			y := sfc[3*k+1]
			z := sfc[3*k+2]
			m.addElem(Cube, 1,
				vtx(x, y, z), vtx(x+1, y, z), vtx(x+1, y+1, z), vtx(x, y+1, z),
				vtx(x, y, z+1), vtx(x+1, y, z+1), vtx(x+1, y+1, z+1), vtx(x, y+1, z+1))
		}
	} else {
		vtxP := func(x, y, z int) int {
			return (nx+1)*(ny+1)*(nz+1) + x + (y+z*ny)*nx
		}
		for z := 0; z < nz; z++ {
			for y := 0; y < ny; y++ {
				for x := 0; x < nx; x++ {
					ind := [9]int{
						vtx(x, y, z), vtx(x+1, y, z), vtx(x+1, y+1, z), vtx(x, y+1, z),
						vtx(x, y, z+1), vtx(x+1, y, z+1), vtx(x+1, y+1, z+1), vtx(x, y+1, z+1),
					}
					switch kind {
					case "tet":
						addHexAsTets(m, ind)
					case "wedge":
						addHexAsWedges(m, ind)
					case "pyramid":
						ind[8] = vtxP(x, y, z)
						addHexAsPyramids(m, ind)
					}
				}
			}
		}
	}
	addBoxBoundary(m, nx, ny, nz, kind, vtx)
	return m
}

func addHexAsTets(m *Mesh, ind [9]int) {
	hexToTet := [6][4]int{
		{0, 1, 2, 6}, {0, 5, 1, 6}, {0, 4, 5, 6},
		{0, 2, 3, 6}, {0, 3, 7, 6}, {0, 7, 4, 6},
	}
	for i := 0; i < 6; i++ {
		m.addElem(Tetrahedron, 1,
			ind[hexToTet[i][0]], ind[hexToTet[i][1]], ind[hexToTet[i][2]], ind[hexToTet[i][3]])
	}
}

func addHexAsWedges(m *Mesh, ind [9]int) {
	hexToWdg := [2][6]int{
		{0, 1, 2, 4, 5, 6}, {0, 2, 3, 4, 6, 7},
	}
	for i := 0; i < 2; i++ {
		w := hexToWdg[i]
		m.addElem(Wedge, 1, ind[w[0]], ind[w[1]], ind[w[2]], ind[w[3]], ind[w[4]], ind[w[5]])
	}
}

func addHexAsPyramids(m *Mesh, ind [9]int) {
	hexToPyr := [6][5]int{
		{0, 1, 2, 3, 8}, {0, 4, 5, 1, 8}, {1, 5, 6, 2, 8},
		{2, 6, 7, 3, 8}, {3, 7, 4, 0, 8}, {7, 6, 5, 4, 8},
	}
	for i := 0; i < 6; i++ {
		p := hexToPyr[i]
		m.addElem(Pyramid, 1, ind[p[0]], ind[p[1]], ind[p[2]], ind[p[3]], ind[p[4]])
	}
}

func addBoxBoundary(m *Mesh, nx, ny, nz int, kind string, vtx func(x, y, z int) int) {
	trisOnZ := kind == "tet" || kind == "wedge"
	trisOnSides := kind == "tet"
	// bottom attribute 1, top 6, left 5, right 3, front 2, back 4
	for y := 0; y < ny; y++ {
		for x := 0; x < nx; x++ {
			q := [4]int{vtx(x, y, 0), vtx(x, y+1, 0), vtx(x+1, y+1, 0), vtx(x+1, y, 0)}
			addBdrQuad(m, q, 1, trisOnZ)
		}
	}
	for y := 0; y < ny; y++ {
		for x := 0; x < nx; x++ {
			q := [4]int{vtx(x, y, nz), vtx(x+1, y, nz), vtx(x+1, y+1, nz), vtx(x, y+1, nz)}
			addBdrQuad(m, q, 6, trisOnZ)
		}
	}
	for z := 0; z < nz; z++ {
		for y := 0; y < ny; y++ {
			q := [4]int{vtx(0, y, z), vtx(0, y, z+1), vtx(0, y+1, z+1), vtx(0, y+1, z)}
			addBdrQuad(m, q, 5, trisOnSides)
		}
	}
	for z := 0; z < nz; z++ {
		for y := 0; y < ny; y++ {
			q := [4]int{vtx(nx, y, z), vtx(nx, y+1, z), vtx(nx, y+1, z+1), vtx(nx, y, z+1)}
			addBdrQuad(m, q, 3, trisOnSides)
		}
	}
	for x := 0; x < nx; x++ {
		for z := 0; z < nz; z++ {
			q := [4]int{vtx(x, 0, z), vtx(x+1, 0, z), vtx(x+1, 0, z+1), vtx(x, 0, z+1)}
			addBdrQuad(m, q, 2, trisOnSides)
		}
	}
	for x := 0; x < nx; x++ {
		for z := 0; z < nz; z++ {
			q := [4]int{vtx(x, ny, z), vtx(x, ny, z+1), vtx(x+1, ny, z+1), vtx(x+1, ny, z)}
			addBdrQuad(m, q, 4, trisOnSides)
		}
	}
}

func addBdrQuad(m *Mesh, q [4]int, attr int, asTriangles bool) {
	if asTriangles {
		m.addBdr(Triangle, attr, q[0], q[1], q[2])
		m.addBdr(Triangle, attr, q[0], q[2], q[3])
		return
	}
	m.addBdr(Square, attr, q[0], q[1], q[2], q[3])
}
