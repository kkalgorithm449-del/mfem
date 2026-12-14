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

// ErrConformingMesh is returned by ReadNCMeshFile for a conforming MFEM mesh
// such as star.mesh. Those files are not NC meshes and have no vertex_parents
// section. An MFEM NC mesh that omits vertex_parents is still read, and its
// hanging list is empty: zero hanging nodes.
var ErrConformingMesh = errors.New("conforming mesh has no hanging nodes")

// refTypeChildren matches mesh/ncmesh_tables.hpp ref_type_num_children.
// Index is the ref_type bit mask (X=1, Y=2, Z=4).
var refTypeChildren = [8]int{0, 2, 2, 4, 2, 4, 4, 8}

// Edge tables for wedge and pyramid match fem/geom.cpp Geometry::Constants.
// Segment, triangle, square, tet, and cube edges live in geom.go.
var (
	wedgeEdges = [9][2]int{
		{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5},
	}
	pyramidEdges = [8][2]int{
		{0, 1}, {1, 2}, {3, 2}, {0, 3}, {0, 4}, {1, 4}, {2, 4}, {3, 4},
	}
)

const defaultVertexScale = 0.5

// VertexParent is one master-slave row of the vertex_parents section.
// Vertex lies on the master edge from P1 to P2. Scale is 1/2 for v1.0 files,
// which do not store a scale, and the stored value for v1.1.
type VertexParent struct {
	Vertex int
	P1, P2 int
	Scale  float64
}

// NCElement is one row of the NC elements section. A leaf (RefType 0) stores
// corner node ids in Nodes. A refined element stores child element indices in
// Children. Unused is set when the geometry field is negative.
type NCElement struct {
	Rank     int
	Attr     int
	Geom     Geom
	RefType  int
	Nodes    []int
	Children []int
	Unused   bool
}

// IsLeaf reports whether e is an unrefined element.
func (e NCElement) IsLeaf() bool {
	return !e.Unused && e.RefType == 0
}

// NCBoundary is one row of the NC boundary section.
type NCBoundary struct {
	Attr  int
	Geom  Geom
	Nodes []int
}

// NCMesh is a partial reader for "MFEM NC mesh v1.0" and "MFEM NC mesh v1.1".
//
// It records the element hierarchy, boundary, top-level coordinates, and the
// vertex_parents master-slave rows from the file. Hanging is the subset of
// those rows whose master edge is still an edge of a leaf element; those
// vertices are the hanging nodes. This is not a port of mesh/ncmesh.cpp:
// nothing here refines or derefines a mesh, builds slave faces, or assembles
// constraint matrices.
type NCMesh struct {
	Dim      int
	MyRank   int
	SpaceDim int

	Elements      []NCElement
	Boundary      []NCBoundary
	VertexParents []VertexParent
	Hanging       []VertexParent
	Coordinates   [][3]float64
	RootState     []int
}

// NumElements is the number of rows in the elements section, including
// refined parents. It is not a leaf count.
func (m *NCMesh) NumElements() int {
	if m == nil {
		return 0
	}
	return len(m.Elements)
}

// NumLeaves is the number of elements with ref_type 0.
func (m *NCMesh) NumLeaves() int {
	if m == nil {
		return 0
	}
	n := 0
	for _, el := range m.Elements {
		if el.IsLeaf() {
			n++
		}
	}
	return n
}

// HangingVertices returns the hanging vertex ids in file order.
func (m *NCMesh) HangingVertices() []int {
	if m == nil || len(m.Hanging) == 0 {
		return []int{}
	}
	ids := make([]int, len(m.Hanging))
	for i, h := range m.Hanging {
		ids[i] = h.Vertex
	}
	return ids
}

// ReadNCMeshFile reads an MFEM NC mesh from path.
// A conforming MFEM mesh returns ErrConformingMesh.
func ReadNCMeshFile(path string) (*NCMesh, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	m, err := readNCMesh(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, nil
}

func readNCMesh(r io.Reader) (*NCMesh, error) {
	if r == nil {
		return nil, errors.New("mesh: nil reader")
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	p := newParser(data)
	header, err := p.must("header")
	if err != nil {
		return nil, err
	}
	version, err := ncVersion(header)
	if err != nil {
		return nil, p.fail(err)
	}
	if err := p.mustSection("dimension"); err != nil {
		return nil, err
	}
	dim, err := p.mustInt("dimension", 1)
	if err != nil {
		return nil, err
	}
	if dim > 3 {
		return nil, p.fail(fmt.Errorf("unsupported dimension %d", dim))
	}

	ident, err := p.word("section")
	if err != nil {
		return nil, err
	}
	myRank := 0
	if ident == "rank" {
		myRank, err = p.mustInt("rank", 0)
		if err != nil {
			return nil, err
		}
		ident, err = p.word("section")
		if err != nil {
			return nil, err
		}
	}
	if ident == "sfc_version" {
		sfc, err := p.mustInt("sfc_version", 0)
		if err != nil {
			return nil, err
		}
		if sfc != 0 {
			return nil, p.fail(fmt.Errorf("unsupported sfc_version %d", sfc))
		}
		ident, err = p.word("section")
		if err != nil {
			return nil, err
		}
	}
	if ident != "elements" {
		return nil, p.fail(fmt.Errorf("expected section %q, found %q", "elements", ident))
	}
	ne, err := p.mustInt("element count", 0)
	if err != nil {
		return nil, err
	}
	elems, err := p.readNCElements(ne)
	if err != nil {
		return nil, err
	}
	nroots, err := linkNCParents(elems)
	if err != nil {
		return nil, p.fail(err)
	}
	nodes, err := leafNodeSet(elems)
	if err != nil {
		return nil, p.fail(err)
	}

	m := &NCMesh{
		Dim:           dim,
		MyRank:        myRank,
		Elements:      elems,
		Boundary:      []NCBoundary{},
		VertexParents: []VertexParent{},
		Coordinates:   [][3]float64{},
	}
	ident, err = p.word("section")
	if err != nil {
		return nil, err
	}
	if ident == "boundary" {
		boundary, err := p.readNCBoundary(nodes)
		if err != nil {
			return nil, err
		}
		m.Boundary = boundary
		ident, err = p.word("section")
		if err != nil {
			return nil, err
		}
	}
	if ident == "vertex_parents" {
		parents, err := p.readVertexParents(version, nodes)
		if err != nil {
			return nil, err
		}
		m.VertexParents = parents
		ident, err = p.word("section")
		if err != nil {
			return nil, err
		}
	}
	if ident == "vertex_to_knotspan" {
		return nil, p.fail(errors.New("vertex_to_knotspan sections are not read"))
	}
	if ident == "root_state" {
		states, err := p.readRootState(nroots)
		if err != nil {
			return nil, err
		}
		m.RootState = states
		ident, err = p.word("section")
		if err != nil {
			return nil, err
		}
	}
	if ident != "coordinates" {
		return nil, p.fail(fmt.Errorf("expected section %q, found %q", "coordinates", ident))
	}
	coords, space, err := p.readNCCoordinates()
	if err != nil {
		return nil, err
	}
	m.Coordinates = coords
	m.SpaceDim = space
	if err := checkTopLevelCoordinates(nodes, m.VertexParents, len(coords)); err != nil {
		return nil, p.fail(err)
	}
	hanging, err := hangingParents(elems, m.VertexParents)
	if err != nil {
		return nil, p.fail(err)
	}
	m.Hanging = hanging
	if err := p.endNC(); err != nil {
		return nil, err
	}
	return m, nil
}

func ncVersion(header string) (int, error) {
	if err := checkHeader(header); err == nil {
		return 0, ErrConformingMesh
	} else if errors.Is(err, errNURBS) {
		return 0, err
	}
	fields := strings.Fields(header)
	if len(fields) == 4 && fields[0] == "MFEM" && fields[1] == "NC" && fields[2] == "mesh" {
		switch fields[3] {
		case "v1.0":
			return 10, nil
		case "v1.1":
			return 11, nil
		default:
			return 0, fmt.Errorf("unsupported NC mesh version %q", fields[3])
		}
	}
	return 0, fmt.Errorf("expected an MFEM NC mesh v1.0 header, found %q", header)
}

func (p *parser) word(what string) (string, error) {
	s, err := p.must(what)
	if err != nil {
		return "", err
	}
	if err := rejectKeyword(s); err != nil {
		return "", p.fail(err)
	}
	fields := strings.Fields(s)
	if len(fields) != 1 {
		return "", p.fail(fmt.Errorf("expected %s, found %q", what, s))
	}
	return fields[0], nil
}

func (p *parser) endNC() error {
	s, err := p.next()
	if err == io.EOF {
		return nil
	}
	if err != nil {
		return err
	}
	if err := rejectKeyword(s); err != nil {
		return p.fail(err)
	}
	if s != "mfem_mesh_end" {
		return p.fail(fmt.Errorf("unsupported section %q", s))
	}
	s, err = p.next()
	if err == io.EOF {
		return nil
	}
	if err != nil {
		return err
	}
	return p.fail(fmt.Errorf("unexpected content %q after mfem_mesh_end", s))
}

func parseIntFields(line string) ([]int, error) {
	fields := strings.Fields(line)
	if len(fields) == 0 {
		return nil, errors.New("expected integers")
	}
	out := make([]int, len(fields))
	for i, f := range fields {
		n, err := strconv.Atoi(f)
		if err != nil {
			return nil, fmt.Errorf("invalid integer %q", f)
		}
		out[i] = n
	}
	return out, nil
}

func supportedNCGeom(g Geom) bool {
	switch g {
	case Segment, Triangle, Square, Tetrahedron, Cube, Wedge, Pyramid:
		return true
	default:
		return false
	}
}

func supportedNCBoundary(g Geom) bool {
	switch g {
	case Point, Segment, Triangle, Square:
		return true
	default:
		return false
	}
}

func (p *parser) readNCElements(n int) ([]NCElement, error) {
	elems := make([]NCElement, 0, n)
	for i := 0; i < n; i++ {
		line, err := p.must("element")
		if err != nil {
			return nil, err
		}
		el, err := parseNCElementLine(line)
		if err != nil {
			return nil, p.fail(err)
		}
		elems = append(elems, el)
	}
	return elems, nil
}

func parseNCElementLine(line string) (NCElement, error) {
	if err := rejectKeyword(line); err != nil {
		return NCElement{}, err
	}
	f, err := parseIntFields(line)
	if err != nil {
		return NCElement{}, err
	}
	if len(f) < 3 {
		return NCElement{}, fmt.Errorf("invalid element %q", line)
	}
	el := NCElement{Rank: f[0], Attr: f[1], Geom: Geom(f[2])}
	if el.Geom < 0 {
		if len(f) != 3 {
			return NCElement{}, fmt.Errorf("unused element has extra fields %q", line)
		}
		el.Unused = true
		return el, nil
	}
	if !supportedNCGeom(el.Geom) {
		return NCElement{}, fmt.Errorf("unsupported geometry %d", int(el.Geom))
	}
	if len(f) < 4 {
		return NCElement{}, fmt.Errorf("invalid element %q", line)
	}
	ref := f[3]
	if ref < 0 || ref >= len(refTypeChildren) {
		return NCElement{}, fmt.Errorf("invalid ref_type %d", ref)
	}
	el.RefType = ref
	rest := f[4:]
	if ref == 0 {
		nv := NumVerts(el.Geom)
		if len(rest) != nv {
			return NCElement{}, fmt.Errorf("geometry %d: got %d vertices, want %d", int(el.Geom), len(rest), nv)
		}
		for _, id := range rest {
			if id < 0 {
				return NCElement{}, fmt.Errorf("invalid vertex index %d", id)
			}
		}
		el.Nodes = rest
		return el, nil
	}
	nch := refTypeChildren[ref]
	if len(rest) != nch {
		return NCElement{}, fmt.Errorf("ref_type %d: got %d children, want %d", ref, len(rest), nch)
	}
	el.Children = rest
	return el, nil
}

func linkNCParents(elems []NCElement) (int, error) {
	parent := make([]int, len(elems))
	for i, el := range elems {
		if el.Unused {
			parent[i] = -2
		} else {
			parent[i] = -1
		}
	}
	for i, el := range elems {
		seen := make(map[int]struct{}, len(el.Children))
		for _, c := range el.Children {
			if c < 0 || c >= len(elems) || c == i {
				return 0, fmt.Errorf("element %d references invalid child %d", i, c)
			}
			if _, dup := seen[c]; dup {
				return 0, fmt.Errorf("element %d repeats child %d", i, c)
			}
			seen[c] = struct{}{}
			if parent[c] != -1 {
				return 0, fmt.Errorf("element %d cannot have two parents", c)
			}
			parent[c] = i
		}
	}
	nroots := 0
	for _, p := range parent {
		if p == -1 {
			nroots++
		}
	}
	if len(elems) > 0 && nroots == 0 {
		return 0, errors.New("no root elements")
	}
	for i := nroots; i < len(elems); i++ {
		if parent[i] == -1 {
			return 0, fmt.Errorf("only the first %d elements can be roots; element %d has no parent", nroots, i)
		}
	}
	return nroots, nil
}

func leafNodeSet(elems []NCElement) (map[int]struct{}, error) {
	nodes := make(map[int]struct{})
	for i, el := range elems {
		if !el.IsLeaf() {
			continue
		}
		if len(el.Nodes) != NumVerts(el.Geom) {
			return nil, fmt.Errorf("element %d has %d vertices", i, len(el.Nodes))
		}
		for _, id := range el.Nodes {
			nodes[id] = struct{}{}
		}
	}
	return nodes, nil
}

func (p *parser) readNCBoundary(nodes map[int]struct{}) ([]NCBoundary, error) {
	n, err := p.mustInt("boundary count", 0)
	if err != nil {
		return nil, err
	}
	bdr := make([]NCBoundary, 0, n)
	for i := 0; i < n; i++ {
		line, err := p.must("boundary element")
		if err != nil {
			return nil, err
		}
		b, err := parseNCBoundaryLine(line)
		if err != nil {
			return nil, p.fail(err)
		}
		for _, id := range b.Nodes {
			if _, ok := nodes[id]; !ok {
				return nil, p.fail(fmt.Errorf("boundary element %d references vertex %d", i, id))
			}
		}
		bdr = append(bdr, b)
	}
	return bdr, nil
}

func parseNCBoundaryLine(line string) (NCBoundary, error) {
	if err := rejectKeyword(line); err != nil {
		return NCBoundary{}, err
	}
	f, err := parseIntFields(line)
	if err != nil {
		return NCBoundary{}, err
	}
	if len(f) < 2 {
		return NCBoundary{}, fmt.Errorf("invalid boundary element %q", line)
	}
	b := NCBoundary{Attr: f[0], Geom: Geom(f[1])}
	if !supportedNCBoundary(b.Geom) {
		return NCBoundary{}, fmt.Errorf("unsupported boundary geometry %d", int(b.Geom))
	}
	nv := NumVerts(b.Geom)
	if len(f) != nv+2 {
		return NCBoundary{}, fmt.Errorf("boundary geometry %d: got %d vertices, want %d", int(b.Geom), len(f)-2, nv)
	}
	for _, id := range f[2:] {
		if id < 0 {
			return NCBoundary{}, fmt.Errorf("invalid vertex index %d", id)
		}
	}
	b.Nodes = f[2:]
	return b, nil
}

func (p *parser) readVertexParents(version int, nodes map[int]struct{}) ([]VertexParent, error) {
	n, err := p.mustInt("vertex_parents count", 0)
	if err != nil {
		return nil, err
	}
	parents := make([]VertexParent, 0, n)
	seenSlave := make(map[int]struct{}, n)
	seenEdge := make(map[edgeKey]int, n)
	scaled := version == 11
	for i := 0; i < n; i++ {
		line, err := p.must("vertex parent")
		if err != nil {
			return nil, err
		}
		vp, err := parseVertexParent(line, scaled)
		if err != nil {
			return nil, p.fail(err)
		}
		if _, ok := nodes[vp.Vertex]; !ok {
			return nil, p.fail(fmt.Errorf("vertex %d not found", vp.Vertex))
		}
		if _, ok := nodes[vp.P1]; !ok {
			return nil, p.fail(fmt.Errorf("parent %d not found", vp.P1))
		}
		if _, ok := nodes[vp.P2]; !ok {
			return nil, p.fail(fmt.Errorf("parent %d not found", vp.P2))
		}
		if _, dup := seenSlave[vp.Vertex]; dup {
			return nil, p.fail(fmt.Errorf("vertex %d has two parent rows", vp.Vertex))
		}
		seenSlave[vp.Vertex] = struct{}{}
		key := edgeKeyOf(vp.P1, vp.P2)
		if prev, dup := seenEdge[key]; dup {
			return nil, p.fail(fmt.Errorf("parents (%d, %d) already assigned to vertex %d", vp.P1, vp.P2, prev))
		}
		seenEdge[key] = vp.Vertex
		parents = append(parents, vp)
	}
	return parents, nil
}

func parseVertexParent(line string, scaled bool) (VertexParent, error) {
	if err := rejectKeyword(line); err != nil {
		return VertexParent{}, err
	}
	fields := strings.Fields(line)
	want := 3
	if scaled {
		want = 4
	}
	if len(fields) != want {
		return VertexParent{}, fmt.Errorf("invalid vertex parent %q", line)
	}
	nums, err := parseIntFields(strings.Join(fields[:3], " "))
	if err != nil {
		return VertexParent{}, err
	}
	vp := VertexParent{Vertex: nums[0], P1: nums[1], P2: nums[2], Scale: defaultVertexScale}
	if vp.Vertex < 0 || vp.P1 < 0 || vp.P2 < 0 || vp.Vertex == vp.P1 || vp.Vertex == vp.P2 || vp.P1 == vp.P2 {
		return VertexParent{}, fmt.Errorf("invalid vertex parent %q", line)
	}
	if scaled {
		scale, err := strconv.ParseFloat(fields[3], 64)
		if err != nil || math.IsNaN(scale) || math.IsInf(scale, 0) {
			return VertexParent{}, fmt.Errorf("invalid scale %q", fields[3])
		}
		vp.Scale = scale
	}
	return vp, nil
}

func (p *parser) readRootState(nroots int) ([]int, error) {
	n, err := p.mustInt("root_state count", 0)
	if err != nil {
		return nil, err
	}
	if n > nroots {
		return nil, p.fail(fmt.Errorf("too many root states: %d for %d roots", n, nroots))
	}
	states := make([]int, n)
	for i := 0; i < n; i++ {
		line, err := p.must("root_state")
		if err != nil {
			return nil, err
		}
		f, err := parseIntFields(line)
		if err != nil || len(f) != 1 {
			if err == nil {
				err = fmt.Errorf("invalid root_state %q", line)
			}
			return nil, p.fail(err)
		}
		states[i] = f[0]
	}
	return states, nil
}

func (p *parser) readNCCoordinates() ([][3]float64, int, error) {
	nv, err := p.mustInt("coordinate count", 0)
	if err != nil {
		return nil, 0, err
	}
	if nv == 0 {
		return [][3]float64{}, 0, nil
	}
	space, err := p.mustInt("coordinate dimension", 1)
	if err != nil {
		return nil, 0, err
	}
	if space > 3 {
		return nil, 0, p.fail(fmt.Errorf("unsupported coordinate dimension %d", space))
	}
	coords := make([][3]float64, nv)
	for i := 0; i < nv; i++ {
		line, err := p.must("coordinate")
		if err != nil {
			return nil, 0, err
		}
		v, err := parseCoords(line, space)
		if err != nil {
			return nil, 0, p.fail(err)
		}
		coords[i] = v
	}
	return coords, space, nil
}

func checkTopLevelCoordinates(nodes map[int]struct{}, parents []VertexParent, ncoord int) error {
	slave := make(map[int]struct{}, len(parents))
	for _, vp := range parents {
		slave[vp.Vertex] = struct{}{}
	}
	maxTop := -1
	for id := range nodes {
		if _, ok := slave[id]; ok {
			continue
		}
		if id > maxTop {
			maxTop = id
		}
	}
	need := 0
	if maxTop >= 0 {
		need = maxTop + 1
	}
	if ncoord < need {
		return fmt.Errorf("coordinates cover %d vertices, need %d top-level nodes", ncoord, need)
	}
	return nil
}

func hangingParents(elems []NCElement, parents []VertexParent) ([]VertexParent, error) {
	edges, err := leafEdgeSet(elems)
	if err != nil {
		return nil, err
	}
	out := make([]VertexParent, 0)
	for _, vp := range parents {
		if _, ok := edges[edgeKeyOf(vp.P1, vp.P2)]; ok {
			out = append(out, vp)
		}
	}
	return out, nil
}

func leafEdgeSet(elems []NCElement) (map[edgeKey]struct{}, error) {
	edges := make(map[edgeKey]struct{})
	for i, el := range elems {
		if !el.IsLeaf() {
			continue
		}
		local, ok := geomEdges(el.Geom)
		if !ok {
			return nil, fmt.Errorf("element %d has no edge table", i)
		}
		if len(el.Nodes) != NumVerts(el.Geom) {
			return nil, fmt.Errorf("element %d has %d vertices", i, len(el.Nodes))
		}
		for _, e := range local {
			edges[edgeKeyOf(el.Nodes[e[0]], el.Nodes[e[1]])] = struct{}{}
		}
	}
	return edges, nil
}

func geomEdges(g Geom) ([][2]int, bool) {
	switch g {
	case Segment:
		return [][2]int{{0, 1}}, true
	case Triangle:
		return triEdges[:], true
	case Square:
		return quadEdges[:], true
	case Tetrahedron:
		return tetEdges[:], true
	case Cube:
		return cubeEdges[:], true
	case Wedge:
		return wedgeEdges[:], true
	case Pyramid:
		return pyramidEdges[:], true
	default:
		return nil, false
	}
}
