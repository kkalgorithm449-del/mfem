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

package l2

import (
	"fmt"
	"math"
	"sort"

	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

// Velocity is a constant advection field β = (X, Y).
type Velocity struct {
	X, Y float64
}

// AssembleMass returns the L2 mass matrix.
// On the reference triangle the order-0 entry is the area 1/2, and the
// order-1 entries sum to that same area because the hats form a partition
// of unity.
func AssembleMass(s *Space) (*linalg.SparseMatrix, error) {
	return assemble(s, true, nil, false)
}

// AssembleAdvection returns K in M du/dt = K u for example 9.
// The inflow boundary value is 0. Inflow is β·n_outward < 0.
func AssembleAdvection(s *Space, beta Velocity) (*linalg.SparseMatrix, error) {
	return assemble(s, false, &beta, true)
}

// AssembleMassPlusAdvection returns M+K. The sum is not SPD; example 9
// does not solve it with PCG.
func AssembleMassPlusAdvection(s *Space, beta Velocity) (*linalg.SparseMatrix, error) {
	return assemble(s, true, &beta, true)
}

// assembleAdvection is AssembleAdvection with the inflow boundary term optional.
// With the boundary term omitted, a divergence-free velocity gives K 1 = 0.
func assembleAdvection(s *Space, beta Velocity, inflowBoundary bool) (*linalg.SparseMatrix, error) {
	return assemble(s, false, &beta, inflowBoundary)
}

func assemble(s *Space, mass bool, beta *Velocity, inflowBoundary bool) (*linalg.SparseMatrix, error) {
	if s == nil || s.mesh == nil {
		return nil, fmt.Errorf("l2: nil space")
	}
	n := s.TrueVSize()
	mat := linalg.NewSparseMatrix(n, n)
	if mass {
		for e := 0; e < s.mesh.NE(); e++ {
			if err := s.addMass(mat, e); err != nil {
				return nil, err
			}
		}
	}
	if beta != nil {
		for e := 0; e < s.mesh.NE(); e++ {
			if err := s.addConvection(mat, e, *beta); err != nil {
				return nil, err
			}
		}
		faces, err := collectFaces(s.mesh)
		if err != nil {
			return nil, err
		}
		for _, f := range faces {
			e2 := -1
			if f.n == 2 {
				e2 = f.elems[1]
			}
			if err := s.addFace(mat, f.elems[0], e2, f.a, f.b, *beta, inflowBoundary); err != nil {
				return nil, err
			}
		}
	}
	mat.Finalize()
	return mat, nil
}

func (s *Space) addMass(mat *linalg.SparseMatrix, e int) error {
	_, det, err := s.triangle(e)
	if err != nil {
		return err
	}
	area := math.Abs(det) / 2
	dofs := s.ElementDofs(e)
	if s.order == 0 {
		mat.Add(dofs[0], dofs[0], area)
		return nil
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			w := area / 12
			if i == j {
				w = area / 6
			}
			mat.Add(dofs[i], dofs[j], w)
		}
	}
	return nil
}

// addConvection assembles -∫ (β·∇φ_j) φ_i on one element.
// Order 0 has a constant shape, so this term is zero.
func (s *Space) addConvection(mat *linalg.SparseMatrix, e int, beta Velocity) error {
	v, det, err := s.triangle(e)
	if err != nil {
		return err
	}
	if s.order == 0 {
		return nil
	}
	grad := physicalGradients(v, det)
	// Each order-1 hat integrates to |det|/6 over the physical triangle.
	weight := math.Abs(det) / 6
	dofs := s.ElementDofs(e)
	for j := 0; j < 3; j++ {
		bdot := beta.X*grad[j][0] + beta.Y*grad[j][1]
		col := -bdot * weight
		if col == 0 {
			continue
		}
		for i := 0; i < 3; i++ {
			mat.Add(dofs[i], dofs[j], col)
		}
	}
	return nil
}

// addFace assembles the upwind numerical flux on one edge.
//
// n is the outward normal of element e1, scaled so |n| is the edge length.
// The upwind element is the one the velocity comes from: e1 when β·n >= 0,
// otherwise the neighbor. Only the downwind test functions see the jump,
//
//	∫ |β·n| (u_upwind - u_downwind) v_downwind.
//
// On the boundary the neighbor value is the inflow data. That data is 0, so
// an inflow edge (β·n < 0) contributes ∫ (β·n) φ_i φ_j and an outflow edge
// contributes nothing. A tangential edge has β·n = 0 and is skipped.
//
// For a divergence-free velocity the volume term on a constant state is 0.
// Each interior face then cancels inside the downwind row (+∫β·n from the
// upwind unknown, -∫β·n from the downwind unknown), so with no boundary
// contribution the advection residual of a constant state is zero.
func (s *Space) addFace(mat *linalg.SparseMatrix, e1, e2, p, q int, beta Velocity, inflowBoundary bool) error {
	v1, _, err := s.triangle(e1)
	if err != nil {
		return err
	}
	la, err := localVertex(s.mesh.ElemVerts[e1], p)
	if err != nil {
		return fmt.Errorf("l2: element %d: %w", e1, err)
	}
	lb, err := localVertex(s.mesh.ElemVerts[e1], q)
	if err != nil {
		return fmt.Errorf("l2: element %d: %w", e1, err)
	}
	normal := outwardNormal(v1, la, lb)
	un := beta.X*normal[0] + beta.Y*normal[1]
	if un == 0 {
		return nil
	}
	if e2 < 0 {
		if !inflowBoundary || un >= 0 {
			return nil
		}
		return s.addEdgeCoupling(mat, e1, e1, p, q, un)
	}
	if un > 0 {
		// e1 is upwind, e2 is downwind.
		if err := s.addEdgeCoupling(mat, e2, e1, p, q, un); err != nil {
			return err
		}
		return s.addEdgeCoupling(mat, e2, e2, p, q, -un)
	}
	// e2 is upwind, e1 is downwind. un < 0, and -un = |β·n| integrated.
	if err := s.addEdgeCoupling(mat, e1, e2, p, q, -un); err != nil {
		return err
	}
	return s.addEdgeCoupling(mat, e1, e1, p, q, un)
}

// addEdgeCoupling adds scale * ∫_0^1 φ_test φ_trial ds.
// scale already carries (β·n) times the edge length. p and q are the global
// endpoints, so both elements use the same parameter along the edge.
func (s *Space) addEdgeCoupling(mat *linalg.SparseMatrix, testElem, trialElem, p, q int, scale float64) error {
	if scale == 0 {
		return nil
	}
	tp, tq, err := s.edgeLocals(testElem, p, q)
	if err != nil {
		return err
	}
	up, uq, err := s.edgeLocals(trialElem, p, q)
	if err != nil {
		return err
	}
	testDofs := s.ElementDofs(testElem)
	trialDofs := s.ElementDofs(trialElem)
	for i := 0; i < s.ndof; i++ {
		for j := 0; j < s.ndof; j++ {
			c := edgeMass(s.order, i, tp, tq, j, up, uq)
			if c == 0 {
				continue
			}
			mat.Add(testDofs[i], trialDofs[j], scale*c)
		}
	}
	return nil
}

func (s *Space) edgeLocals(elem, p, q int) (localP, localQ int, err error) {
	if s.order == 0 {
		return 0, 0, nil
	}
	localP, err = localVertex(s.mesh.ElemVerts[elem], p)
	if err != nil {
		return 0, 0, fmt.Errorf("l2: element %d: %w", elem, err)
	}
	localQ, err = localVertex(s.mesh.ElemVerts[elem], q)
	if err != nil {
		return 0, 0, fmt.Errorf("l2: element %d: %w", elem, err)
	}
	return localP, localQ, nil
}

// edgeMass is ∫_0^1 φ_i φ_j ds on a straight edge.
// Order 0 uses φ = 1, so the integral is 1.
// Order 1 uses the endpoint hats: 1/3 on a diagonal entry and 1/6 on the
// cross term. A dof opposite the edge is zero on that edge.
func edgeMass(order, i, iP, iQ, j, jP, jQ int) float64 {
	if order == 0 {
		return 1
	}
	hi := hatAt(i, iP, iQ)
	hj := hatAt(j, jP, jQ)
	if hi == 0 || hj == 0 {
		return 0
	}
	if hi == hj {
		return 1.0 / 3.0
	}
	return 1.0 / 6.0
}

// hatAt reports which endpoint hat a local dof is: 1 at p, 2 at q, 0 otherwise.
func hatAt(local, localP, localQ int) int {
	switch local {
	case localP:
		return 1
	case localQ:
		return 2
	default:
		return 0
	}
}

func localVertex(verts []int, global int) (int, error) {
	for i, id := range verts {
		if id == global {
			return i, nil
		}
	}
	return 0, fmt.Errorf("missing vertex %d", global)
}

func (s *Space) triangle(e int) (v [3][2]float64, det float64, err error) {
	if s.mesh == nil || e < 0 || e >= s.mesh.NE() || e >= len(s.mesh.ElemVerts) {
		return v, 0, fmt.Errorf("l2: element %d is outside the mesh", e)
	}
	ids := s.mesh.ElemVerts[e]
	if len(ids) != 3 {
		return v, 0, fmt.Errorf("l2: element %d has %d vertices", e, len(ids))
	}
	for i := 0; i < 3; i++ {
		id := ids[i]
		if id < 0 || id >= len(s.mesh.Vertices) {
			return v, 0, fmt.Errorf("l2: element %d references vertex %d", e, id)
		}
		v[i][0] = s.mesh.Vertices[id][0]
		v[i][1] = s.mesh.Vertices[id][1]
	}
	det = (v[1][0]-v[0][0])*(v[2][1]-v[0][1]) - (v[1][1]-v[0][1])*(v[2][0]-v[0][0])
	if det == 0 || math.IsNaN(det) || math.IsInf(det, 0) {
		return v, 0, fmt.Errorf("l2: element %d has a singular Jacobian", e)
	}
	return v, det, nil
}

// physicalGradients returns ∇_x φ for the three order-1 hats.
// x = v0 + (v1-v0) ξ + (v2-v0) η, and ∇_x φ = J^{-T} ∇_ξ φ.
func physicalGradients(v [3][2]float64, det float64) [3][2]float64 {
	j00 := v[1][0] - v[0][0]
	j10 := v[1][1] - v[0][1]
	j01 := v[2][0] - v[0][0]
	j11 := v[2][1] - v[0][1]
	ref := [3][2]float64{{-1, -1}, {1, 0}, {0, 1}}
	var g [3][2]float64
	for i, r := range ref {
		g[i][0] = (j11*r[0] - j10*r[1]) / det
		g[i][1] = (-j01*r[0] + j00*r[1]) / det
	}
	return g
}

// outwardNormal is the 90-degree rotate of the edge tangent, flipped so it
// points out of the triangle. Its length equals the edge length, which is the
// surface Jacobian of a straight edge.
func outwardNormal(v [3][2]float64, a, b int) [2]float64 {
	tx := v[b][0] - v[a][0]
	ty := v[b][1] - v[a][1]
	nx, ny := ty, -tx
	cx := (v[0][0] + v[1][0] + v[2][0]) / 3
	cy := (v[0][1] + v[1][1] + v[2][1]) / 3
	mx := 0.5 * (v[a][0] + v[b][0])
	my := 0.5 * (v[a][1] + v[b][1])
	if nx*(mx-cx)+ny*(my-cy) < 0 {
		nx, ny = -nx, -ny
	}
	return [2]float64{nx, ny}
}

type faceKey struct {
	a, b int
}

type face struct {
	elems [2]int
	n     int
	a, b  int
}

func collectFaces(m *mesh.Mesh) ([]face, error) {
	type group struct {
		elems []int
	}
	groups := make(map[faceKey]*group)
	var keys []faceKey
	localEdges := [3][2]int{{0, 1}, {1, 2}, {2, 0}}
	for e := 0; e < m.NE(); e++ {
		if m.ElemGeom[e] != mesh.Triangle {
			return nil, fmt.Errorf("l2: element %d has geometry %s; only triangles are supported", e, m.ElemGeom[e])
		}
		ev := m.ElemVerts[e]
		if len(ev) != 3 {
			return nil, fmt.Errorf("l2: element %d has %d vertices", e, len(ev))
		}
		for _, loc := range localEdges {
			p, q := ev[loc[0]], ev[loc[1]]
			if p == q {
				return nil, fmt.Errorf("l2: element %d has a repeated vertex", e)
			}
			if p > q {
				p, q = q, p
			}
			k := faceKey{p, q}
			g := groups[k]
			if g == nil {
				g = &group{}
				groups[k] = g
				keys = append(keys, k)
			}
			g.elems = append(g.elems, e)
		}
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].a != keys[j].a {
			return keys[i].a < keys[j].a
		}
		return keys[i].b < keys[j].b
	})
	faces := make([]face, 0, len(keys))
	for _, k := range keys {
		g := groups[k]
		f := face{a: k.a, b: k.b, elems: [2]int{-1, -1}}
		seen := make(map[int]struct{}, len(g.elems))
		for _, e := range g.elems {
			if _, ok := seen[e]; ok {
				continue
			}
			seen[e] = struct{}{}
			if f.n == 2 {
				return nil, fmt.Errorf("l2: edge %d-%d is shared by more than two elements", k.a, k.b)
			}
			f.elems[f.n] = e
			f.n++
		}
		if f.n == 0 {
			continue
		}
		faces = append(faces, f)
	}
	return faces, nil
}
