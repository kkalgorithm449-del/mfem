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
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
)

var (
	errNURBS = errors.New("NURBS meshes are not supported")
	errNodes = errors.New("nodes sections are not supported")
)

type elemGroup struct {
	geom  []Geom
	attr  []int
	verts [][]int
}

type parser struct {
	lines []string
	i     int
	line  int
}

func newParser(data []byte) *parser {
	text := strings.TrimPrefix(string(data), "\uFEFF")
	return &parser{lines: strings.Split(text, "\n")}
}

func (p *parser) fail(err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("mesh: line %d: %w", p.line, err)
}

// next returns the next non-blank, non-comment line.
func (p *parser) next() (string, error) {
	for p.i < len(p.lines) {
		p.line = p.i + 1
		s := strings.TrimSpace(p.lines[p.i])
		p.i++
		if s == "" || s[0] == '#' {
			continue
		}
		return s, nil
	}
	return "", io.EOF
}

func (p *parser) must(what string) (string, error) {
	s, err := p.next()
	if err == io.EOF {
		return "", fmt.Errorf("mesh: unexpected end of file while reading %s", what)
	}
	return s, err
}

func rejectKeyword(line string) error {
	fields := strings.Fields(line)
	if len(fields) == 0 {
		return nil
	}
	low := strings.ToLower(fields[0])
	if strings.Contains(low, "nurbs") {
		return errNURBS
	}
	if low == "nodes" {
		return errNodes
	}
	return nil
}

const (
	formatMFEM = iota
	formatVTK
	formatInline
	formatXMLVTK
)

func firstContentLine(text string) string {
	for _, line := range strings.Split(text, "\n") {
		s := strings.TrimSpace(line)
		if s != "" {
			return s
		}
	}
	return ""
}

func detectFormat(text string) int {
	line := firstContentLine(text)
	low := strings.ToLower(line)
	switch {
	case strings.HasPrefix(low, "<?xml") || strings.HasPrefix(low, "<vtkfile"):
		return formatXMLVTK
	case strings.HasPrefix(line, "# vtk DataFile Version"):
		return formatVTK
	case line == "MFEM INLINE mesh v1.0":
		return formatInline
	default:
		return formatMFEM
	}
}

func checkHeader(line string) error {
	if strings.Contains(strings.ToLower(line), "nurbs") {
		return errNURBS
	}
	fields := strings.Fields(line)
	if len(fields) < 2 || fields[0] != "MFEM" || fields[1] != "mesh" {
		return fmt.Errorf("expected an MFEM mesh v1.0 header, found %q", line)
	}
	switch len(fields) {
	case 2:
		return nil
	case 3:
		if fields[2] == "v1.0" || fields[2] == "v1.2" {
			return nil
		}
		return fmt.Errorf("unsupported mesh version %q", fields[2])
	default:
		return fmt.Errorf("unsupported mesh header %q", line)
	}
}

func (p *parser) mustSection(want string) error {
	s, err := p.must(want + " section")
	if err != nil {
		return err
	}
	if err := rejectKeyword(s); err != nil {
		return p.fail(err)
	}
	if s != want {
		return p.fail(fmt.Errorf("expected section %q, found %q", want, s))
	}
	return nil
}

func (p *parser) mustInt(what string, min int) (int, error) {
	s, err := p.must(what)
	if err != nil {
		return 0, err
	}
	if err := rejectKeyword(s); err != nil {
		return 0, p.fail(err)
	}
	fields := strings.Fields(s)
	if len(fields) != 1 {
		return 0, p.fail(fmt.Errorf("expected one integer for %s, found %q", what, s))
	}
	n, err := strconv.Atoi(fields[0])
	if err != nil || n < min {
		return 0, p.fail(fmt.Errorf("invalid %s %q", what, s))
	}
	return n, nil
}

func parseElementLine(line string) (attr int, g Geom, verts []int, err error) {
	if err := rejectKeyword(line); err != nil {
		return 0, Invalid, nil, err
	}
	fields := strings.Fields(line)
	if len(fields) < 2 {
		return 0, Invalid, nil, fmt.Errorf("invalid element %q", line)
	}
	attr, err = strconv.Atoi(fields[0])
	if err != nil {
		return 0, Invalid, nil, fmt.Errorf("invalid attribute %q", fields[0])
	}
	gi, err := strconv.Atoi(fields[1])
	if err != nil {
		return 0, Invalid, nil, fmt.Errorf("invalid geometry %q", fields[1])
	}
	g = Geom(gi)
	nv, ok := vertexCount(g)
	if !ok {
		return 0, g, nil, fmt.Errorf("unsupported geometry %d", gi)
	}
	if len(fields) != nv+2 {
		return 0, g, nil, fmt.Errorf("geometry %d: got %d vertices, want %d", gi, len(fields)-2, nv)
	}
	verts = make([]int, nv)
	for i := 0; i < nv; i++ {
		verts[i], err = strconv.Atoi(fields[i+2])
		if err != nil || verts[i] < 0 {
			return 0, g, nil, fmt.Errorf("invalid vertex index %q", fields[i+2])
		}
	}
	return attr, g, verts, nil
}

func (p *parser) readElements(n int) (elemGroup, error) {
	g := elemGroup{
		geom:  make([]Geom, n),
		attr:  make([]int, n),
		verts: make([][]int, n),
	}
	for i := 0; i < n; i++ {
		line, err := p.must("element")
		if err != nil {
			return elemGroup{}, err
		}
		attr, geom, verts, err := parseElementLine(line)
		if err != nil {
			return elemGroup{}, p.fail(err)
		}
		g.attr[i] = attr
		g.geom[i] = geom
		g.verts[i] = verts
	}
	return g, nil
}

func parseCoords(line string, space int) ([3]float64, error) {
	if err := rejectKeyword(line); err != nil {
		return [3]float64{}, err
	}
	fields := strings.Fields(line)
	if len(fields) != space {
		return [3]float64{}, fmt.Errorf("expected %d coordinates, found %d", space, len(fields))
	}
	var v [3]float64
	for i := 0; i < space; i++ {
		x, err := strconv.ParseFloat(fields[i], 64)
		if err != nil || math.IsNaN(x) || math.IsInf(x, 0) {
			return [3]float64{}, fmt.Errorf("invalid coordinate %q", fields[i])
		}
		v[i] = x
	}
	return v, nil
}

func (m *Mesh) checkVertexRefs() error {
	nv := len(m.Vertices)
	for i, ev := range m.ElemVerts {
		for _, id := range ev {
			if id >= nv {
				return fmt.Errorf("mesh: element %d references vertex %d", i, id)
			}
		}
	}
	for i, ev := range m.BdrVerts {
		for _, id := range ev {
			if id >= nv {
				return fmt.Errorf("mesh: boundary element %d references vertex %d", i, id)
			}
		}
	}
	return nil
}

func (p *parser) finish(m *Mesh) (*Mesh, error) {
	s, err := p.next()
	if err == io.EOF {
		return m, nil
	}
	if err != nil {
		return nil, err
	}
	if err := rejectKeyword(s); err != nil {
		return nil, p.fail(err)
	}
	if s != "mfem_mesh_end" {
		return nil, p.fail(fmt.Errorf("unsupported section %q", s))
	}
	s, err = p.next()
	if err == io.EOF {
		return m, nil
	}
	if err != nil {
		return nil, err
	}
	return nil, p.fail(fmt.Errorf("unexpected content %q after mfem_mesh_end", s))
}

// ReadMesh reads an MFEM mesh v1.0 (or v1.2 with the same sections) from r.
// A header that contains NURBS is read as an MFEM NURBS mesh v1.0.
func ReadMesh(r io.Reader) (*Mesh, error) {
	if r == nil {
		return nil, errors.New("mesh: nil reader")
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	text := strings.TrimPrefix(string(data), "\uFEFF")
	switch detectFormat(text) {
	case formatVTK:
		return readVTK(text)
	case formatInline:
		return readInline(text)
	case formatXMLVTK:
		return nil, errors.New("mesh: XML VTK is not supported")
	}
	if headerHasNURBS(text) {
		return readNURBS(text)
	}
	p := newParser(data)
	header, err := p.must("header")
	if err != nil {
		return nil, err
	}
	if err := checkHeader(header); err != nil {
		return nil, p.fail(err)
	}
	if err := p.mustSection("dimension"); err != nil {
		return nil, err
	}
	dim, err := p.mustInt("dimension", 0)
	if err != nil {
		return nil, err
	}
	if err := p.mustSection("elements"); err != nil {
		return nil, err
	}
	ne, err := p.mustInt("element count", 0)
	if err != nil {
		return nil, err
	}
	elems, err := p.readElements(ne)
	if err != nil {
		return nil, err
	}

	name, err := p.must("section")
	if err != nil {
		return nil, err
	}
	if err := rejectKeyword(name); err != nil {
		return nil, p.fail(err)
	}
	bdr := elemGroup{
		geom:  make([]Geom, 0),
		attr:  make([]int, 0),
		verts: make([][]int, 0),
	}
	switch name {
	case "boundary":
		nb, err := p.mustInt("boundary count", 0)
		if err != nil {
			return nil, err
		}
		bdr, err = p.readElements(nb)
		if err != nil {
			return nil, err
		}
		if err := p.mustSection("vertices"); err != nil {
			return nil, err
		}
	case "vertices":
	default:
		return nil, p.fail(fmt.Errorf("unsupported section %q", name))
	}

	nv, err := p.mustInt("vertex count", 0)
	if err != nil {
		return nil, err
	}
	space, err := p.mustInt("coordinate dimension", 1)
	if err != nil {
		return nil, err
	}
	if space > 3 {
		return nil, p.fail(fmt.Errorf("unsupported coordinate dimension %d", space))
	}
	vertices := make([][3]float64, nv)
	for i := 0; i < nv; i++ {
		line, err := p.must("vertex")
		if err != nil {
			return nil, err
		}
		v, err := parseCoords(line, space)
		if err != nil {
			return nil, p.fail(err)
		}
		vertices[i] = v
	}

	m := &Mesh{
		Dim:       dim,
		Vertices:  vertices,
		ElemGeom:  elems.geom,
		ElemAttr:  elems.attr,
		ElemVerts: elems.verts,
		BdrGeom:   bdr.geom,
		BdrAttr:   bdr.attr,
		BdrVerts:  bdr.verts,
		spaceDim:  space,
	}
	if err := m.checkVertexRefs(); err != nil {
		return nil, err
	}
	return p.finish(m)
}

// ReadMeshFile reads an MFEM mesh v1.0 from path.
func ReadMeshFile(path string) (*Mesh, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	m, err := ReadMesh(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, nil
}
