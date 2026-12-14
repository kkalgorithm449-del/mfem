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
	"strconv"
	"strings"
)

// ReadNURBS reads an MFEM NURBS mesh v1.0 from r.
// Dimension is the patch-topology dimension. PatchCount is the number of
// patches. ControlPointCount is the number of control points.
// Knot insertion, refinement, and NURBS finite-element spaces are left unread.
func ReadNURBS(r io.Reader) (*Mesh, error) {
	if r == nil {
		return nil, errors.New("mesh: nil reader")
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	text := strings.TrimPrefix(string(data), "\uFEFF")
	if !headerHasNURBS(text) {
		return nil, errors.New("mesh: not a NURBS mesh")
	}
	return readNURBS(text)
}

func headerHasNURBS(text string) bool {
	return strings.Contains(strings.ToLower(firstContentLine(text)), "nurbs")
}

func readNURBS(text string) (*Mesh, error) {
	header, rest, headerLine, err := splitFirstContent(text)
	if err != nil {
		return nil, errors.New("mesh: empty NURBS mesh")
	}
	if err := classifyNURBSHeader(header); err != nil {
		return nil, fmt.Errorf("mesh: line %d: %w", headerLine, err)
	}
	s := newNURBSScan(rest, headerLine+1)

	if err := s.keyword("dimension"); err != nil {
		return nil, err
	}
	dim, err := s.count("dimension", 1)
	if err != nil {
		return nil, err
	}
	if dim > 3 {
		return nil, s.errf("unsupported NURBS dimension %d", dim)
	}
	patchG, bdrG, err := nurbsGeoms(dim)
	if err != nil {
		return nil, s.errf("%s", err.Error())
	}

	if err := s.keyword("elements"); err != nil {
		return nil, err
	}
	nPatch, err := s.count("patch count", 1)
	if err != nil {
		return nil, err
	}
	patches, err := s.readElems(nPatch, patchG, "patch")
	if err != nil {
		return nil, err
	}

	if err := s.keyword("boundary"); err != nil {
		return nil, err
	}
	nBdr, err := s.count("boundary count", 0)
	if err != nil {
		return nil, err
	}
	bdr, err := s.readElems(nBdr, bdrG, "boundary element")
	if err != nil {
		return nil, err
	}

	if err := s.keyword("edges"); err != nil {
		return nil, err
	}
	nEdge, err := s.count("edge count", 0)
	if err != nil {
		return nil, err
	}
	if nEdge == 0 {
		return nil, s.errf("NURBS mesh without an edge-to-knotvector map is not supported")
	}
	edges, err := s.readEdges(nEdge)
	if err != nil {
		return nil, err
	}

	if err := s.keyword("vertices"); err != nil {
		return nil, err
	}
	nv, err := s.count("vertex count", 1)
	if err != nil {
		return nil, err
	}

	tok, err := s.must("knotvectors section")
	if err != nil {
		return nil, err
	}
	if tok != "knotvectors" {
		return nil, s.sectionErr("knotvectors", tok)
	}
	nKV, err := s.count("knot vector count", 1)
	if err != nil {
		return nil, err
	}
	kvs, err := s.readKnotVectors(nKV)
	if err != nil {
		return nil, err
	}

	tok, err = s.must("weights section")
	if err != nil {
		return nil, err
	}
	if irregularNURBS(tok) {
		return nil, s.sectionErr("weights", tok)
	}
	if tok != "weights" && tok != "unitweights" && tok != "autoweights" {
		return nil, s.errf("expected %q, found %q", "weights", tok)
	}

	if err := checkNURBSRefs(nv, patches, bdr, edges, nKV); err != nil {
		return nil, err
	}
	byPair, err := nurbsEdgeMap(edges)
	if err != nil {
		return nil, err
	}
	if err := checkNURBSTopology(dim, patches, edges, byPair); err != nil {
		return nil, err
	}
	ncp, err := countNURBSControlPoints(dim, nv, patches, edges, kvs, byPair)
	if err != nil {
		return nil, err
	}

	if tok == "weights" {
		if err := s.readWeights(ncp); err != nil {
			return nil, err
		}
	}
	vdim, cps, err := s.readControlPoints(ncp)
	if err != nil {
		return nil, err
	}
	if tok, err := s.next(); err != io.EOF {
		if err != nil {
			return nil, err
		}
		return nil, s.errf("unexpected token %q after NURBS control points", tok)
	}

	vertices := make([][3]float64, nv)
	copy(vertices, cps[:nv])
	elemGeom, elemAttr, elemVerts := nurbsGroup(patches)
	bdrGeom, bdrAttr, bdrVerts := nurbsGroup(bdr)
	m := &Mesh{
		Dim:           dim,
		Vertices:      vertices,
		ElemGeom:      elemGeom,
		ElemAttr:      elemAttr,
		ElemVerts:     elemVerts,
		BdrGeom:       bdrGeom,
		BdrAttr:       bdrAttr,
		BdrVerts:      bdrVerts,
		spaceDim:      vdim,
		nurbs:         true,
		controlPoints: cps,
	}
	if err := m.checkVertexRefs(); err != nil {
		return nil, err
	}
	return m, nil
}

func classifyNURBSHeader(line string) error {
	if line == "MFEM NURBS mesh v1.0" {
		return nil
	}
	if strings.Contains(strings.ToLower(line), "nc-patch") {
		return errors.New("NURBS NC-patch meshes are not supported")
	}
	return fmt.Errorf("unsupported NURBS mesh header %q", line)
}

func nurbsGeoms(dim int) (patch, boundary Geom, err error) {
	switch dim {
	case 1:
		return Segment, Point, nil
	case 2:
		return Square, Segment, nil
	case 3:
		return Cube, Square, nil
	default:
		return Invalid, Invalid, fmt.Errorf("unsupported NURBS dimension %d", dim)
	}
}

func splitFirstContent(text string) (line, rest string, lineNum int, err error) {
	lineNum = 1
	i := 0
	for i < len(text) {
		j := i
		for j < len(text) && text[j] != '\n' {
			j++
		}
		raw := text[i:j]
		hasNL := j < len(text)
		next := j
		if hasNL {
			next = j + 1
		}
		if trim := strings.TrimSpace(raw); trim != "" {
			if hasNL {
				return trim, text[next:], lineNum, nil
			}
			return trim, "", lineNum, nil
		}
		if !hasNL {
			break
		}
		lineNum++
		i = next
	}
	return "", "", lineNum, io.EOF
}

type nurbsScan struct {
	text    string
	i       int
	line    int
	tokLine int
}

func newNURBSScan(text string, line int) *nurbsScan {
	if line < 1 {
		line = 1
	}
	return &nurbsScan{text: text, line: line, tokLine: line}
}

func (s *nurbsScan) errf(format string, args ...any) error {
	return fmt.Errorf("mesh: line %d: %s", s.tokLine, fmt.Sprintf(format, args...))
}

func (s *nurbsScan) next() (string, error) {
	for s.i < len(s.text) {
		c := s.text[s.i]
		switch c {
		case '\n':
			s.line++
			s.i++
			continue
		case ' ', '\t', '\r', '\v', '\f':
			s.i++
			continue
		case '#':
			for s.i < len(s.text) && s.text[s.i] != '\n' {
				s.i++
			}
			continue
		}
		s.tokLine = s.line
		start := s.i
		for s.i < len(s.text) {
			c = s.text[s.i]
			if c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f' || c == '#' {
				break
			}
			s.i++
		}
		return s.text[start:s.i], nil
	}
	s.tokLine = s.line
	return "", io.EOF
}

func (s *nurbsScan) must(what string) (string, error) {
	tok, err := s.next()
	if err == io.EOF {
		return "", fmt.Errorf("mesh: line %d: unexpected end of file while reading %s", s.line, what)
	}
	return tok, err
}

func (s *nurbsScan) keyword(want string) error {
	tok, err := s.must(want + " section")
	if err != nil {
		return err
	}
	if tok != want {
		return s.sectionErr(want, tok)
	}
	return nil
}

func (s *nurbsScan) sectionErr(want, got string) error {
	if msg := irregularNURBSMessage(got); msg != "" {
		return s.errf("%s", msg)
	}
	return s.errf("expected %q, found %q", want, got)
}

func irregularNURBS(tok string) bool {
	return irregularNURBSMessage(tok) != ""
}

func irregularNURBSMessage(tok string) string {
	switch tok {
	case "patches":
		return "NURBS patches section is not supported"
	case "spacing", "refinements", "knotvector_refinements":
		return "NURBS spacing formulas are not supported"
	case "mesh_elements":
		return "NURBS mesh_elements section is not supported"
	case "periodic":
		return "periodic NURBS meshes are not supported"
	default:
		return ""
	}
}

const maxNURBSCount = 1 << 20

func (s *nurbsScan) intToken(what string) (int, error) {
	tok, err := s.must(what)
	if err != nil {
		return 0, err
	}
	n, err := strconv.Atoi(tok)
	if err != nil {
		return 0, s.errf("invalid %s %q", what, tok)
	}
	return n, nil
}

func (s *nurbsScan) count(what string, min int) (int, error) {
	n, err := s.intToken(what)
	if err != nil {
		return 0, err
	}
	if n < min {
		return 0, s.errf("invalid %s %d", what, n)
	}
	if n > maxNURBSCount {
		return 0, s.errf("%s %d is too large", what, n)
	}
	return n, nil
}

func (s *nurbsScan) floatToken(what string) (float64, error) {
	tok, err := s.must(what)
	if err != nil {
		return 0, err
	}
	x, err := strconv.ParseFloat(tok, 64)
	if err != nil || math.IsNaN(x) || math.IsInf(x, 0) {
		return 0, s.errf("expected a %s number, found %q", what, tok)
	}
	return x, nil
}

type nurbsElem struct {
	attr  int
	geom  Geom
	verts []int
}

func (s *nurbsScan) readElems(n int, want Geom, what string) ([]nurbsElem, error) {
	nv, ok := vertexCount(want)
	if !ok || nv <= 0 {
		return nil, s.errf("unsupported NURBS geometry %d", int(want))
	}
	out := make([]nurbsElem, n)
	for i := 0; i < n; i++ {
		attr, err := s.intToken(what + " attribute")
		if err != nil {
			return nil, err
		}
		gi, err := s.intToken(what + " geometry")
		if err != nil {
			return nil, err
		}
		if Geom(gi) != want {
			return nil, s.errf("%s %d has geometry %d, want %d", what, i, gi, int(want))
		}
		verts := make([]int, nv)
		for k := 0; k < nv; k++ {
			verts[k], err = s.intToken(what + " vertex")
			if err != nil {
				return nil, err
			}
			if verts[k] < 0 {
				return nil, s.errf("invalid vertex index %d", verts[k])
			}
		}
		out[i] = nurbsElem{attr: attr, geom: want, verts: verts}
	}
	return out, nil
}

type nurbsEdge struct {
	v0, v1 int
	kv     int
}

func flipIndex(i int) int { return -1 - i }

func unsignIndex(i int) int {
	if i < 0 {
		return -1 - i
	}
	return i
}

func (s *nurbsScan) readEdges(n int) ([]nurbsEdge, error) {
	out := make([]nurbsEdge, n)
	for i := 0; i < n; i++ {
		ki, err := s.intToken("knot vector index")
		if err != nil {
			return nil, err
		}
		v0, err := s.intToken("edge vertex")
		if err != nil {
			return nil, err
		}
		v1, err := s.intToken("edge vertex")
		if err != nil {
			return nil, err
		}
		if v0 < 0 || v1 < 0 {
			return nil, s.errf("invalid edge vertex")
		}
		if v0 == v1 {
			return nil, s.errf("degenerate NURBS edge %d", i)
		}
		signed := ki
		// Mesh::LoadPatchTopo stores a negative knot-vector index when the
		// file lists the edge vertices in descending order.
		if v0 > v1 {
			signed = flipIndex(ki)
		}
		out[i] = nurbsEdge{v0: v0, v1: v1, kv: signed}
	}
	return out, nil
}

type nurbsKnot struct {
	ncp int
}

func (s *nurbsScan) readKnotVectors(n int) ([]nurbsKnot, error) {
	out := make([]nurbsKnot, n)
	for i := 0; i < n; i++ {
		order, err := s.intToken("knot vector order")
		if err != nil {
			return nil, err
		}
		ncp, err := s.intToken("knot vector control points")
		if err != nil {
			return nil, err
		}
		if order < 0 || order > maxNURBSCount {
			return nil, s.errf("invalid NURBS knot vector order %d", order)
		}
		if ncp < 2 || ncp > maxNURBSCount {
			return nil, s.errf("NURBS knot vector %d has %d control points", i, ncp)
		}
		nknots := ncp + order + 1
		if nknots < ncp || nknots > maxNURBSCount {
			return nil, s.errf("NURBS knot vector %d is too large", i)
		}
		var prev float64
		for k := 0; k < nknots; k++ {
			x, err := s.floatToken("knot")
			if err != nil {
				return nil, err
			}
			if k > 0 && x < prev {
				return nil, s.errf("NURBS knot vector %d is not nondecreasing", i)
			}
			prev = x
		}
		out[i] = nurbsKnot{ncp: ncp}
	}
	return out, nil
}

func (s *nurbsScan) readWeights(n int) error {
	for range n {
		tok, err := s.must("weight")
		if err != nil {
			return err
		}
		x, perr := strconv.ParseFloat(tok, 64)
		if perr != nil || math.IsNaN(x) || math.IsInf(x, 0) {
			return s.errf("expected %d weights, found %q", n, tok)
		}
	}
	return nil
}

func (s *nurbsScan) readControlPoints(ncp int) (int, [][3]float64, error) {
	if err := s.keyword("FiniteElementSpace"); err != nil {
		return 0, nil, err
	}
	tok, err := s.must("FiniteElementCollection")
	if err != nil {
		return 0, nil, err
	}
	if strings.TrimSuffix(tok, ":") != "FiniteElementCollection" {
		return 0, nil, s.errf("expected FiniteElementCollection, found %q", tok)
	}
	name, err := s.must("finite element collection")
	if err != nil {
		return 0, nil, err
	}
	if !nurbsCollection(name) {
		return 0, nil, s.errf("unsupported NURBS finite element collection %q", name)
	}
	tok, err = s.must("VDim")
	if err != nil {
		return 0, nil, err
	}
	if strings.TrimSuffix(tok, ":") != "VDim" {
		return 0, nil, s.errf("expected VDim, found %q", tok)
	}
	vdim, err := s.count("vector dimension", 1)
	if err != nil {
		return 0, nil, err
	}
	if vdim > 3 {
		return 0, nil, s.errf("unsupported NURBS vector dimension %d", vdim)
	}
	tok, err = s.must("Ordering")
	if err != nil {
		return 0, nil, err
	}
	if strings.TrimSuffix(tok, ":") != "Ordering" {
		return 0, nil, s.errf("expected Ordering, found %q", tok)
	}
	ordering, err := s.intToken("ordering")
	if err != nil {
		return 0, nil, err
	}
	if ordering != 0 && ordering != 1 {
		return 0, nil, s.errf("unsupported NURBS ordering %d", ordering)
	}
	nval := ncp * vdim
	if vdim != 0 && nval/vdim != ncp {
		return 0, nil, s.errf("NURBS control-point data is too large")
	}
	data := make([]float64, nval)
	for i := range data {
		data[i], err = s.floatToken("control point")
		if err != nil {
			return 0, nil, err
		}
	}
	cps := make([][3]float64, ncp)
	for dof := 0; dof < ncp; dof++ {
		for c := 0; c < vdim; c++ {
			idx := dof*vdim + c
			if ordering == 0 {
				idx = c*ncp + dof
			}
			cps[dof][c] = data[idx]
		}
	}
	return vdim, cps, nil
}

func nurbsCollection(name string) bool {
	if name == "NURBS" {
		return true
	}
	rest, ok := strings.CutPrefix(name, "NURBS")
	if !ok || rest == "" {
		return false
	}
	for _, c := range rest {
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

func checkNURBSRefs(nv int, patches, bdr []nurbsElem, edges []nurbsEdge, nkv int) error {
	if err := checkNURBSElemVerts(patches, nv, "patch"); err != nil {
		return err
	}
	if err := checkNURBSElemVerts(bdr, nv, "boundary element"); err != nil {
		return err
	}
	for i, e := range edges {
		if e.v0 < 0 || e.v0 >= nv || e.v1 < 0 || e.v1 >= nv {
			return fmt.Errorf("mesh: NURBS edge %d references a vertex out of range", i)
		}
		id := unsignIndex(e.kv)
		if id < 0 || id >= nkv {
			return fmt.Errorf("mesh: NURBS edge %d references knot vector %d", i, id)
		}
	}
	return nil
}

func checkNURBSElemVerts(elems []nurbsElem, nv int, what string) error {
	for i, el := range elems {
		for _, id := range el.verts {
			if id < 0 || id >= nv {
				return fmt.Errorf("mesh: NURBS %s %d references vertex %d", what, i, id)
			}
		}
	}
	return nil
}

func nurbsEdgeMap(edges []nurbsEdge) (map[edgeKey]int, error) {
	m := make(map[edgeKey]int, len(edges))
	for i, e := range edges {
		k := edgeKeyOf(e.v0, e.v1)
		if _, ok := m[k]; ok {
			return nil, fmt.Errorf("mesh: duplicate NURBS edge between vertices %d and %d", e.v0, e.v1)
		}
		m[k] = i
	}
	return m, nil
}

func sameVertexPair(a, b, c, d int) bool {
	return (a == c && b == d) || (a == d && b == c)
}

func checkNURBSTopology(dim int, patches []nurbsElem, edges []nurbsEdge, byPair map[edgeKey]int) error {
	if dim == 1 {
		if len(edges) != len(patches) {
			return fmt.Errorf("mesh: NURBS edge count %d does not match patch count %d", len(edges), len(patches))
		}
		for i, el := range patches {
			if !sameVertexPair(edges[i].v0, edges[i].v1, el.verts[0], el.verts[1]) {
				return fmt.Errorf("mesh: inconsistent NURBS edge-to-knotvector mapping on patch %d", i)
			}
		}
		return nil
	}
	nLocal := 4
	if dim == 3 {
		nLocal = 12
	}
	for pi, el := range patches {
		signed := make([]int, nLocal)
		for local := 0; local < nLocal; local++ {
			var e [2]int
			if dim == 3 {
				e = cubeEdges[local]
			} else {
				e = quadEdges[local]
			}
			a := el.verts[e[0]]
			b := el.verts[e[1]]
			idx, ok := byPair[edgeKeyOf(a, b)]
			if !ok {
				return fmt.Errorf("mesh: NURBS patch %d is missing an edge", pi)
			}
			s := edges[idx].kv
			if a > b {
				s = flipIndex(s)
			}
			signed[local] = s
		}
		if dim == 2 {
			if signed[0] != flipIndex(signed[2]) || signed[1] != flipIndex(signed[3]) {
				return fmt.Errorf("mesh: inconsistent NURBS edge-to-knotvector mapping on patch %d", pi)
			}
			continue
		}
		if signed[0] != signed[2] || signed[0] != signed[4] || signed[0] != signed[6] ||
			signed[1] != signed[3] || signed[1] != signed[5] || signed[1] != signed[7] ||
			signed[8] != signed[9] || signed[8] != signed[10] || signed[8] != signed[11] {
			return fmt.Errorf("mesh: inconsistent NURBS edge-to-knotvector mapping on patch %d", pi)
		}
	}
	return nil
}

func knotNCP(edges []nurbsEdge, kvs []nurbsKnot, edge int) int {
	return kvs[unsignIndex(edges[edge].kv)].ncp
}

func addCount(n, extra int) (int, error) {
	if extra < 0 || n < 0 {
		return 0, errors.New("mesh: negative NURBS control-point contribution")
	}
	if n > (int(^uint(0)>>1))-extra {
		return 0, errors.New("mesh: NURBS control-point count overflows")
	}
	return n + extra, nil
}

func mulCount(a, b int) (int, error) {
	if a < 0 || b < 0 {
		return 0, errors.New("mesh: negative NURBS control-point contribution")
	}
	if a != 0 && b > (int(^uint(0)>>1))/a {
		return 0, errors.New("mesh: NURBS control-point count overflows")
	}
	return a * b, nil
}

// countNURBSControlPoints follows NURBSExtension::GenerateOffsets.
// Patch vertices each contribute one control point. Each edge contributes
// NCP-2. A 2D patch topology has NumOfFaces == 0, so face interiors are the
// patch terms. A 3D mesh adds a product on each unique face and on each hex.
func countNURBSControlPoints(dim, nv int, patches []nurbsElem, edges []nurbsEdge, kvs []nurbsKnot, byPair map[edgeKey]int) (int, error) {
	n := nv
	var err error
	if dim > 1 {
		for i := range edges {
			n, err = addCount(n, knotNCP(edges, kvs, i)-2)
			if err != nil {
				return 0, err
			}
		}
	}
	if dim == 3 {
		seen := make(map[quadKey]struct{})
		for pi, el := range patches {
			for _, face := range cubeFaces {
				vs := [4]int{
					el.verts[face[0]], el.verts[face[1]],
					el.verts[face[2]], el.verts[face[3]],
				}
				key := quadKeyOf(vs[0], vs[1], vs[2], vs[3])
				if _, ok := seen[key]; ok {
					continue
				}
				seen[key] = struct{}{}
				e0, ok0 := byPair[edgeKeyOf(vs[0], vs[1])]
				e1, ok1 := byPair[edgeKeyOf(vs[1], vs[2])]
				if !ok0 || !ok1 {
					return 0, fmt.Errorf("mesh: NURBS patch %d face is missing an edge", pi)
				}
				prod, err := mulCount(knotNCP(edges, kvs, e0)-2, knotNCP(edges, kvs, e1)-2)
				if err != nil {
					return 0, err
				}
				n, err = addCount(n, prod)
				if err != nil {
					return 0, err
				}
			}
		}
	}
	for pi, el := range patches {
		switch dim {
		case 1:
			n, err = addCount(n, knotNCP(edges, kvs, pi)-2)
		case 2:
			e0, ok0 := byPair[edgeKeyOf(el.verts[quadEdges[0][0]], el.verts[quadEdges[0][1]])]
			e1, ok1 := byPair[edgeKeyOf(el.verts[quadEdges[1][0]], el.verts[quadEdges[1][1]])]
			if !ok0 || !ok1 {
				return 0, fmt.Errorf("mesh: NURBS patch %d is missing an edge", pi)
			}
			var prod int
			prod, err = mulCount(knotNCP(edges, kvs, e0)-2, knotNCP(edges, kvs, e1)-2)
			if err != nil {
				return 0, err
			}
			n, err = addCount(n, prod)
		case 3:
			extras := [3]int{}
			for k, local := range [3]int{0, 3, 8} {
				a := el.verts[cubeEdges[local][0]]
				b := el.verts[cubeEdges[local][1]]
				ei, ok := byPair[edgeKeyOf(a, b)]
				if !ok {
					return 0, fmt.Errorf("mesh: NURBS patch %d is missing an edge", pi)
				}
				extras[k] = knotNCP(edges, kvs, ei) - 2
			}
			var prod int
			prod, err = mulCount(extras[0], extras[1])
			if err != nil {
				return 0, err
			}
			prod, err = mulCount(prod, extras[2])
			if err != nil {
				return 0, err
			}
			n, err = addCount(n, prod)
		}
		if err != nil {
			return 0, err
		}
	}
	if n < nv {
		return 0, fmt.Errorf("mesh: NURBS control-point count %d is below the vertex count %d", n, nv)
	}
	return n, nil
}

func nurbsGroup(elems []nurbsElem) ([]Geom, []int, [][]int) {
	geom := make([]Geom, len(elems))
	attr := make([]int, len(elems))
	verts := make([][]int, len(elems))
	for i, el := range elems {
		geom[i] = el.geom
		attr[i] = el.attr
		verts[i] = append([]int(nil), el.verts...)
	}
	return geom, attr, verts
}
