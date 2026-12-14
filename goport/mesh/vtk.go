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
	"unicode"
)

// readVTK reads one legacy ASCII UNSTRUCTURED_GRID. XML, binary, and VTK HDF
// files return an error. Linear cell types only; vertex order matches MFEM
// except wedges, which use VTKGeometry::PrismMap.
func readVTK(text string) (*Mesh, error) {
	text = strings.ReplaceAll(text, "\r\n", "\n")
	text = strings.ReplaceAll(text, "\r", "\n")
	lines := strings.Split(text, "\n")
	var content []string
	for _, line := range lines {
		s := strings.TrimSpace(line)
		if s != "" {
			content = append(content, s)
		}
	}
	if len(content) < 3 || !strings.HasPrefix(content[0], "# vtk DataFile Version") {
		return nil, fmt.Errorf("mesh: expected a legacy VTK header, found %q", firstOrEmpty(content))
	}
	// content[1] is the title. content[2] is ASCII or BINARY.
	format := content[2]
	if !strings.EqualFold(format, "ASCII") {
		if strings.EqualFold(format, "BINARY") {
			return nil, fmt.Errorf("mesh: binary VTK is not supported")
		}
		return nil, fmt.Errorf("mesh: VTK dataset format %q is not supported", format)
	}
	tok := strings.Fields(strings.Join(content[3:], "\n"))
	c := &vtkCursor{tok: tok}
	if err := c.skipTo("DATASET"); err != nil {
		return nil, err
	}
	kind, err := c.need("DATASET kind")
	if err != nil {
		return nil, err
	}
	if kind != "UNSTRUCTURED_GRID" {
		return nil, fmt.Errorf("mesh: VTK dataset %s is not UNSTRUCTURED_GRID", kind)
	}
	if err := c.skipTo("POINTS"); err != nil {
		return nil, err
	}
	np, err := c.atoi("POINTS count")
	if err != nil {
		return nil, err
	}
	if np < 0 {
		return nil, fmt.Errorf("mesh: VTK POINTS count %d", np)
	}
	ptype, err := c.need("POINTS type")
	if err != nil {
		return nil, err
	}
	if !hasLetter(ptype) {
		return nil, fmt.Errorf("mesh: VTK POINTS type %q", ptype)
	}
	verts := make([][3]float64, np)
	for i := 0; i < np; i++ {
		for k := 0; k < 3; k++ {
			x, err := c.atof("point coordinate")
			if err != nil {
				return nil, err
			}
			verts[i][k] = x
		}
	}
	if err := c.skipTo("CELLS"); err != nil {
		return nil, err
	}
	ncells, err := c.atoi("CELLS count")
	if err != nil {
		return nil, err
	}
	if _, err := c.atoi("CELLS size"); err != nil {
		return nil, err
	}
	cells := make([][]int, ncells)
	for i := 0; i < ncells; i++ {
		nv, err := c.atoi("cell size")
		if err != nil {
			return nil, err
		}
		if nv < 0 {
			return nil, fmt.Errorf("mesh: VTK cell %d has %d vertices", i, nv)
		}
		ids := make([]int, nv)
		for j := 0; j < nv; j++ {
			id, err := c.atoi("cell vertex")
			if err != nil {
				return nil, err
			}
			if id < 0 || id >= np {
				return nil, fmt.Errorf("mesh: VTK cell %d references vertex %d", i, id)
			}
			ids[j] = id
		}
		cells[i] = ids
	}
	word, err := c.need("CELL_TYPES")
	if err != nil {
		return nil, err
	}
	if word != "CELL_TYPES" {
		return nil, fmt.Errorf("mesh: VTK file expected CELL_TYPES, found %q", word)
	}
	nt, err := c.atoi("CELL_TYPES count")
	if err != nil {
		return nil, err
	}
	if nt != ncells {
		return nil, fmt.Errorf("mesh: VTK CELL_TYPES count %d, CELLS count %d", nt, ncells)
	}
	types := make([]int, ncells)
	for i := 0; i < ncells; i++ {
		types[i], err = c.atoi("cell type")
		if err != nil {
			return nil, err
		}
	}
	attrs, err := c.cellAttributes(ncells)
	if err != nil {
		return nil, err
	}

	m := &Mesh{
		Vertices:  verts,
		ElemGeom:  make([]Geom, ncells),
		ElemAttr:  attrs,
		ElemVerts: make([][]int, ncells),
		BdrGeom:   []Geom{},
		BdrAttr:   []int{},
		BdrVerts:  [][]int{},
	}
	dim := -1
	for i := 0; i < ncells; i++ {
		g, err := vtkLinearGeom(types[i])
		if err != nil {
			return nil, err
		}
		want, ok := vertexCount(g)
		if !ok || len(cells[i]) != want {
			return nil, fmt.Errorf("mesh: VTK cell %d type %d has %d vertices, want %d", i, types[i], len(cells[i]), want)
		}
		d := geomDim(g)
		if dim == -1 {
			dim = d
		} else if dim != d {
			return nil, fmt.Errorf("mesh: VTK cell %d has dimension %d, mesh has dimension %d", i, d, dim)
		}
		ids := cells[i]
		if g == Wedge {
			ids = permuteWedge(ids)
		}
		m.ElemGeom[i] = g
		m.ElemVerts[i] = ids
	}
	if dim < 0 {
		dim = 0
	}
	m.Dim = dim
	m.spaceDim = inferSpaceDim(verts)
	if m.spaceDim == 0 {
		m.spaceDim = dim
	}
	return m, nil
}

// permuteWedge converts VTK prism vertex order to MFEM order.
// MFEM vertex k is VTK vertex PrismMap[k] = {0, 2, 1, 3, 5, 4}.
func permuteWedge(vtk []int) []int {
	pm := [6]int{0, 2, 1, 3, 5, 4}
	out := make([]int, 6)
	for k := 0; k < 6; k++ {
		out[k] = vtk[pm[k]]
	}
	return out
}

func vtkLinearGeom(ct int) (Geom, error) {
	switch ct {
	case 1:
		return Point, nil
	case 3:
		return Segment, nil
	case 5:
		return Triangle, nil
	case 9:
		return Square, nil
	case 10:
		return Tetrahedron, nil
	case 12:
		return Cube, nil
	case 13:
		return Wedge, nil
	case 14:
		return Pyramid, nil
	case 21, 22, 24, 26, 27, 28, 29, 32, 68, 69, 70, 71, 72, 73, 74:
		return Invalid, fmt.Errorf("mesh: high-order VTK cell type %d is not supported", ct)
	default:
		return Invalid, fmt.Errorf("mesh: unsupported VTK cell type %d", ct)
	}
}

func inferSpaceDim(verts [][3]float64) int {
	if len(verts) == 0 {
		return 0
	}
	min := verts[0]
	maxv := verts[0]
	for _, v := range verts[1:] {
		for c := 0; c < 3; c++ {
			if v[c] < min[c] {
				min[c] = v[c]
			}
			if v[c] > maxv[c] {
				maxv[c] = v[c]
			}
		}
	}
	span := 0.0
	var diff [3]float64
	for c := 0; c < 3; c++ {
		diff[c] = maxv[c] - min[c]
		if diff[c] > span {
			span = diff[c]
		}
	}
	const tol = 1e-14
	d := 0
	for c := 2; c >= 0; c-- {
		if diff[c] > span*tol {
			d = c + 1
			break
		}
	}
	return d
}

type vtkCursor struct {
	tok []string
	i   int
}

func (c *vtkCursor) next() (string, bool) {
	if c.i >= len(c.tok) {
		return "", false
	}
	s := c.tok[c.i]
	c.i++
	return s, true
}

func (c *vtkCursor) need(what string) (string, error) {
	s, ok := c.next()
	if !ok {
		return "", fmt.Errorf("mesh: unexpected end of VTK file while reading %s", what)
	}
	return s, nil
}

func (c *vtkCursor) skipTo(word string) error {
	for {
		s, ok := c.next()
		if !ok {
			return fmt.Errorf("mesh: VTK file has no %s section", word)
		}
		if s == word {
			return nil
		}
	}
}

func (c *vtkCursor) atoi(what string) (int, error) {
	s, err := c.need(what)
	if err != nil {
		return 0, err
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0, fmt.Errorf("mesh: VTK %s %q", what, s)
	}
	return n, nil
}

func (c *vtkCursor) atof(what string) (float64, error) {
	s, err := c.need(what)
	if err != nil {
		return 0, err
	}
	x, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, fmt.Errorf("mesh: VTK %s %q", what, s)
	}
	return x, nil
}

func (c *vtkCursor) cellAttributes(ncells int) ([]int, error) {
	attrs := make([]int, ncells)
	for i := range attrs {
		attrs[i] = 1
	}
	for {
		s, ok := c.next()
		if !ok {
			return attrs, nil
		}
		if s == "CELL_DATA" {
			if _, err := c.atoi("CELL_DATA count"); err != nil {
				return nil, err
			}
			continue
		}
		if s == "POINT_DATA" {
			return attrs, nil
		}
		if s != "SCALARS" {
			continue
		}
		name, err := c.need("SCALARS name")
		if err != nil {
			return nil, err
		}
		if _, err := c.need("SCALARS type"); err != nil {
			return nil, err
		}
		if name != "material" && name != "attribute" {
			continue
		}
		lut, err := c.need("LOOKUP_TABLE")
		if err != nil {
			return nil, err
		}
		if lut != "LOOKUP_TABLE" {
			return nil, fmt.Errorf("mesh: VTK material array expected LOOKUP_TABLE, found %q", lut)
		}
		kind, err := c.need("LOOKUP_TABLE name")
		if err != nil {
			return nil, err
		}
		if kind != "default" {
			return nil, fmt.Errorf("mesh: VTK LOOKUP_TABLE %q is not supported", kind)
		}
		for i := 0; i < ncells; i++ {
			attrs[i], err = c.atoi("cell attribute")
			if err != nil {
				return nil, err
			}
		}
		return attrs, nil
	}
}

func hasLetter(s string) bool {
	for _, r := range s {
		if unicode.IsLetter(r) {
			return true
		}
	}
	return false
}

func firstOrEmpty(lines []string) string {
	if len(lines) == 0 {
		return ""
	}
	return lines[0]
}
