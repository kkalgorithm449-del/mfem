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

// Command ex1 solves the Poisson problem from MFEM example 1 with the H1
// spaces in goport/fem/discretize.
package main

import (
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strconv"

	"mfem.org/goport/fem/discretize"
	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

// refinementLevels is floor(log(50000/NE) / log(2) / dim), the same count as
// MFEM example 1. The result is how many uniform refinements keep NE <= 50000.
func refinementLevels(ne, dim int) int {
	if ne <= 0 || dim <= 0 {
		return 0
	}
	levels := math.Floor(math.Log(50000.0/float64(ne)) / math.Log(2) / float64(dim))
	if levels < 0 || math.IsNaN(levels) || math.IsInf(levels, 0) {
		return 0
	}
	return int(levels)
}

func run(args []string, stdout, stderr io.Writer) int {
	_, code := solve(args, stdout, stderr)
	return code
}

func solve(args []string, stdout, stderr io.Writer) (*linalg.Vector, int) {
	fs := flag.NewFlagSet("ex1", flag.ContinueOnError)
	fs.SetOutput(stderr)
	meshFile := fs.String("m", "", "Mesh file to use")
	order := fs.Int("o", 1, "Finite element order (1 or 2)")
	vis := fs.Bool("vis", false, "Enable visualization; a socket is not opened")
	noVis := fs.Bool("no-vis", false, "Disable visualization")
	var refineN int
	refineSet := false
	fs.Func("r", "exact number of uniform refinements (default: MFEM formula)", func(s string) error {
		n, err := strconv.Atoi(s)
		if err != nil {
			return fmt.Errorf("invalid refinement count %q", s)
		}
		if n < 0 {
			return fmt.Errorf("refinement count %d is negative", n)
		}
		refineN = n
		refineSet = true
		return nil
	})
	if err := fs.Parse(args); err != nil {
		return nil, 2
	}
	// -vis and -no-vis match MFEM example 1. Visualization does not open a socket.
	_, _ = vis, noVis

	if *meshFile == "" {
		fmt.Fprintln(stderr, "goport/cmd/ex1: -m mesh file is required")
		return nil, 1
	}

	m, err := mesh.ReadMeshFile(*meshFile)
	if err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex1: %v\n", err)
		return nil, 1
	}
	levels := refinementLevels(m.NE(), m.Dimension())
	if refineSet {
		levels = refineN
	}
	for l := 0; l < levels; l++ {
		if err := m.UniformRefinement(); err != nil {
			fmt.Fprintf(stderr, "goport/cmd/ex1: %v\n", err)
			return nil, 1
		}
	}

	fespace, err := discretize.NewH1Space(m, *order)
	if err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex1: %v\n", err)
		return nil, 1
	}
	fmt.Fprintf(stdout, "Number of finite element unknowns: %d\n", fespace.TrueVSize())

	if !linalg.Ready {
		fmt.Fprintln(stderr, "goport/cmd/ex1: linalg package is still a contract stub")
		return nil, 1
	}

	essBdr := make([]int, m.MaxBdrAttribute())
	if len(essBdr) > 0 {
		m.MarkExternalBoundaries(essBdr)
	}
	ess, err := essentialTrueDofs(fespace, essBdr)
	if err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex1: %v\n", err)
		return nil, 1
	}

	b := discretize.NewLinearForm(fespace)
	b.AddDomainIntegrator(discretize.NewDomainLFIntegrator(discretize.ConstantCoefficient{Value: 1}))
	if err := b.Assemble(); err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex1: %v\n", err)
		return nil, 1
	}

	a := discretize.NewBilinearForm(fespace)
	a.AddDiffusion(discretize.ConstantCoefficient{Value: 1})
	if err := a.Assemble(); err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex1: %v\n", err)
		return nil, 1
	}

	A := a.Matrix()
	X := linalg.NewVector(fespace.TrueVSize())
	B := b.Vector().Copy()
	A.EliminateEssentialBC(ess, X, B)
	fmt.Fprintf(stdout, "Size of linear system: %d\n", A.Height())

	prec := linalg.NewGSSmoother(A)
	_, converged := linalg.PCG(A, prec, B, X, 1, 200, 1e-12, 0)
	if !converged {
		fmt.Fprintln(stderr, "goport/cmd/ex1: PCG did not converge")
		return nil, 1
	}
	return X, 0
}

// essentialTrueDofs returns sorted unique dofs constrained by essBdr.
// A vertex on a marked boundary element is essential; its order-1 dof is the
// vertex id. Order 2 also constrains the midpoint dof of each boundary edge.
// On an order-2 hexahedron, the center dof of every marked boundary
// quadrilateral is essential. That dof is ElementDofs(elem)[8+12+localFace],
// where localFace is the cube face with the same four vertex ids, ignoring
// order. The volume dof stays free, and so do interior face centers.
// Triangles have no face-center dof. Midpoint indices come from ElementDofs
// and Edges.
func essentialTrueDofs(fs *discretize.FiniteElementSpace, essBdr []int) ([]int, error) {
	m := fs.Mesh()
	nbe := len(m.BdrVerts)
	if len(m.BdrAttr) < nbe {
		nbe = len(m.BdrAttr)
	}
	if len(m.BdrGeom) < nbe {
		nbe = len(m.BdrGeom)
	}
	verts := make(map[int]struct{})
	bdrEdges := make(map[[2]int]struct{})
	bdrQuads := make(map[[4]int]struct{})
	for i := 0; i < nbe; i++ {
		a := m.BdrAttr[i]
		if a-1 < 0 || a-1 >= len(essBdr) || essBdr[a-1] == 0 {
			continue
		}
		for _, v := range m.BdrVerts[i] {
			verts[v] = struct{}{}
		}
		for _, e := range boundaryEdges(m.BdrGeom[i], m.BdrVerts[i]) {
			bdrEdges[e] = struct{}{}
		}
		if m.BdrGeom[i] == mesh.Square {
			if key, ok := canonicalQuad(m.BdrVerts[i]); ok {
				bdrQuads[key] = struct{}{}
			}
		}
	}

	seen := make(map[int]struct{}, len(verts))
	nd := fs.TrueVSize()
	for v := range verts {
		if v < 0 || v >= nd {
			return nil, fmt.Errorf("boundary vertex %d is outside %d dofs", v, nd)
		}
		seen[v] = struct{}{}
	}
	if fs.Order() >= 2 {
		for pair, dof := range edgeMidpointDofs(fs) {
			if _, ok := bdrEdges[pair]; !ok {
				continue
			}
			if dof < 0 || dof >= nd {
				return nil, fmt.Errorf("boundary edge dof %d is outside %d dofs", dof, nd)
			}
			seen[dof] = struct{}{}
		}
		if fs.Order() == 2 {
			if err := addBoundaryFaceCenters(fs, bdrQuads, seen); err != nil {
				return nil, err
			}
		}
	}
	ids := make([]int, 0, len(seen))
	for id := range seen {
		ids = append(ids, id)
	}
	sort.Ints(ids)
	return ids, nil
}

// cubeLocalFaces matches Geometry::Constants<Geometry::CUBE>::Faces, in the
// element's vertex order. Order-2 face-center dofs follow this order.
var cubeLocalFaces = [][4]int{
	{3, 2, 1, 0},
	{0, 1, 5, 4},
	{1, 2, 6, 5},
	{2, 3, 7, 6},
	{3, 0, 4, 7},
	{4, 5, 6, 7},
}

// canonicalQuad returns four vertex ids in ascending order.
func canonicalQuad(verts []int) ([4]int, bool) {
	if len(verts) != 4 {
		return [4]int{}, false
	}
	q := [4]int{verts[0], verts[1], verts[2], verts[3]}
	sort.Ints(q[:])
	return q, true
}

// addBoundaryFaceCenters marks the face-center dof of each essential boundary
// quadrilateral on an order-2 cube. Interior face centers stay free. Meshes
// without cubes, including triangles, are unchanged.
func addBoundaryFaceCenters(fs *discretize.FiniteElementSpace, bdrQuads map[[4]int]struct{}, seen map[int]struct{}) error {
	if len(bdrQuads) == 0 {
		return nil
	}
	m := fs.Mesh()
	hasCube := false
	for _, g := range m.ElemGeom {
		if g == mesh.Cube {
			hasCube = true
			break
		}
	}
	if !hasCube {
		return nil
	}
	nd := fs.TrueVSize()
	for elem := 0; elem < m.NE(); elem++ {
		if elem >= len(m.ElemGeom) || m.ElemGeom[elem] != mesh.Cube {
			continue
		}
		verts := m.ElemVerts[elem]
		if len(verts) < 8 {
			return fmt.Errorf("cube element %d has %d vertices", elem, len(verts))
		}
		dofs := fs.ElementDofs(elem)
		for fi, loc := range cubeLocalFaces {
			key, ok := canonicalQuad([]int{verts[loc[0]], verts[loc[1]], verts[loc[2]], verts[loc[3]]})
			if !ok {
				continue
			}
			if _, marked := bdrQuads[key]; !marked {
				continue
			}
			slot := 8 + 12 + fi
			if slot >= len(dofs) {
				return fmt.Errorf("element %d face %d center is missing from %d dofs", elem, fi, len(dofs))
			}
			dof := dofs[slot]
			if dof < 0 || dof >= nd {
				return fmt.Errorf("boundary face dof %d is outside %d dofs", dof, nd)
			}
			seen[dof] = struct{}{}
		}
	}
	return nil
}

// boundaryEdges returns the edges of one boundary element, smaller vertex first.
func boundaryEdges(g mesh.Geom, verts []int) [][2]int {
	var loc [][2]int
	switch g {
	case mesh.Segment:
		loc = [][2]int{{0, 1}}
	case mesh.Triangle:
		loc = [][2]int{{0, 1}, {1, 2}, {2, 0}}
	case mesh.Square:
		loc = [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 0}}
	default:
		return nil
	}
	out := make([][2]int, 0, len(loc))
	for _, p := range loc {
		if p[0] >= len(verts) || p[1] >= len(verts) {
			continue
		}
		a, b := verts[p[0]], verts[p[1]]
		if a > b {
			a, b = b, a
		}
		out = append(out, [2]int{a, b})
	}
	return out
}

// edgeMidpointDofs maps each order-2 edge, smaller vertex first, to its dof.
// Edges supplies the vertex pairs in dof order. ElementDofs supplies the dof
// index on an element that contains that edge.
func edgeMidpointDofs(fs *discretize.FiniteElementSpace) map[[2]int]int {
	edges := fs.Edges()
	if len(edges) == 0 {
		return nil
	}
	m := fs.Mesh()
	nv := m.NV()
	out := make(map[[2]int]int, len(edges))
	for elem := 0; elem < m.NE(); elem++ {
		for _, dof := range fs.ElementDofs(elem) {
			if dof < nv || dof >= nv+len(edges) {
				continue
			}
			out[edges[dof-nv]] = dof
		}
	}
	for i, e := range edges {
		if _, ok := out[e]; !ok {
			out[e] = nv + i
		}
	}
	return out
}
