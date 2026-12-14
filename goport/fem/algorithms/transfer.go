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

package algorithms

import (
	"fmt"
	"math"

	"mfem.org/goport/fem"
	"mfem.org/goport/mesh"
)

// vertexMatchTol is how close a fine vertex must lie to a coarse vertex or
// to an edge midpoint. Uniform refinement writes those points as exact
// averages, so this only absorbs a different summation order.
const vertexMatchTol = 1e-12

// ProlongateH1Order1 injects an order-1 H1 grid function from a triangle
// mesh onto a mesh produced by one uniform refinement.
//
// Coarse vertex i keeps its value, and fine vertices 0..nCoarse-1 must be
// those same points. Each new vertex is the midpoint of one coarse edge and
// receives the average of the endpoint values. That is the embedding of
// linears used by interpolation grid transfer. TransferOperator in
// fem/transfer.cpp is not constructed.
func ProlongateH1Order1(coarse *fem.GridFunction, fine *mesh.Mesh) (*fem.GridFunction, error) {
	if coarse == nil || coarse.Space() == nil || coarse.V == nil {
		return nil, fmt.Errorf("algorithms: nil coarse grid function")
	}
	if fine == nil {
		return nil, fmt.Errorf("algorithms: nil fine mesh")
	}
	cm := coarse.Space().Mesh()
	if cm == nil {
		return nil, fmt.Errorf("algorithms: coarse grid function has no mesh")
	}
	if coarse.V.Size() != cm.NV() {
		return nil, fmt.Errorf("algorithms: coarse grid function has %d values for %d vertices", coarse.V.Size(), cm.NV())
	}
	nC := cm.NV()
	if fine.NV() < nC {
		return nil, fmt.Errorf("algorithms: fine mesh has %d vertices, coarse mesh has %d", fine.NV(), nC)
	}
	for i := 0; i < nC; i++ {
		if i >= len(fine.Vertices) || !nearPoint(cm.Vertices[i], fine.Vertices[i], vertexMatchTol) {
			return nil, fmt.Errorf("algorithms: fine vertex %d is not coarse vertex %d", i, i)
		}
	}
	for _, g := range cm.ElemGeom {
		if g != mesh.Triangle {
			return nil, fmt.Errorf("algorithms: coarse mesh is not all triangles")
		}
	}
	for _, g := range fine.ElemGeom {
		if g != mesh.Triangle {
			return nil, fmt.Errorf("algorithms: fine mesh is not all triangles")
		}
	}

	edges, err := coarseEdges(cm)
	if err != nil {
		return nil, err
	}
	valueAt := make([]float64, fine.NV())
	for i := 0; i < nC; i++ {
		valueAt[i] = coarse.V.At(i)
	}
	claimed := make([]bool, fine.NV())
	for _, e := range edges {
		mid := midpoint(cm.Vertices[e[0]], cm.Vertices[e[1]])
		idx, err := findVertex(fine.Vertices, mid, vertexMatchTol)
		if err != nil {
			return nil, err
		}
		if idx < 0 {
			return nil, fmt.Errorf("algorithms: coarse edge %d-%d has no fine midpoint", e[0], e[1])
		}
		if idx < nC {
			return nil, fmt.Errorf("algorithms: midpoint of edge %d-%d lands on a coarse vertex", e[0], e[1])
		}
		val := 0.5 * (coarse.V.At(e[0]) + coarse.V.At(e[1]))
		if claimed[idx] {
			if math.Abs(valueAt[idx]-val) > 1e-12 {
				return nil, fmt.Errorf("algorithms: fine vertex %d matches two edges with different values", idx)
			}
			continue
		}
		claimed[idx] = true
		valueAt[idx] = val
	}
	for i := nC; i < fine.NV(); i++ {
		if !claimed[i] {
			return nil, fmt.Errorf("algorithms: fine vertex %d is not a coarse edge midpoint", i)
		}
	}

	fs, err := fem.NewH1Space(fine, 1)
	if err != nil {
		return nil, err
	}
	out := fem.NewGridFunction(fs)
	for i, v := range valueAt {
		out.V.Set(i, v)
	}
	return out, nil
}

func coarseEdges(m *mesh.Mesh) ([][2]int, error) {
	seen := make(map[[2]int]struct{})
	var edges [][2]int
	if len(m.ElemGeom) != len(m.ElemVerts) {
		return nil, fmt.Errorf("algorithms: element arrays have different lengths")
	}
	for i, g := range m.ElemGeom {
		if g != mesh.Triangle {
			return nil, fmt.Errorf("algorithms: element %d is not a triangle", i)
		}
		v := m.ElemVerts[i]
		if len(v) != 3 {
			return nil, fmt.Errorf("algorithms: triangle %d has %d vertices", i, len(v))
		}
		for _, p := range [][2]int{{v[0], v[1]}, {v[1], v[2]}, {v[2], v[0]}} {
			a, b := p[0], p[1]
			if a < 0 || b < 0 || a >= m.NV() || b >= m.NV() {
				return nil, fmt.Errorf("algorithms: element %d references a missing vertex", i)
			}
			if a > b {
				a, b = b, a
			}
			key := [2]int{a, b}
			if _, ok := seen[key]; ok {
				continue
			}
			seen[key] = struct{}{}
			edges = append(edges, key)
		}
	}
	return edges, nil
}

func midpoint(a, b [3]float64) [3]float64 {
	return [3]float64{(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2}
}

func nearPoint(a, b [3]float64, tol float64) bool {
	return math.Abs(a[0]-b[0]) <= tol && math.Abs(a[1]-b[1]) <= tol && math.Abs(a[2]-b[2]) <= tol
}

func findVertex(verts [][3]float64, p [3]float64, tol float64) (int, error) {
	found := -1
	for i, v := range verts {
		if !nearPoint(v, p, tol) {
			continue
		}
		if found >= 0 {
			return -1, fmt.Errorf("algorithms: two fine vertices match the same point")
		}
		found = i
	}
	return found, nil
}
