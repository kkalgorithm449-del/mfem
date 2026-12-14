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

package discretize

import (
	"testing"

	"mfem.org/goport/mesh"
)

func TestH1NodalInterpolation(t *testing.T) {
	cases := []struct {
		geom  mesh.Geom
		order int
	}{
		{mesh.Segment, 1},
		{mesh.Segment, 2},
		{mesh.Triangle, 1},
		{mesh.Triangle, 2},
		{mesh.Triangle, 3},
		{mesh.Square, 1},
		{mesh.Square, 2},
		{mesh.Tetrahedron, 1},
		{mesh.Tetrahedron, 2},
		{mesh.Cube, 1},
		{mesh.Cube, 2},
	}
	for _, tc := range cases {
		fe, err := NewH1Element(tc.geom, tc.order)
		if err != nil {
			t.Fatal(err)
		}
		if fe.NDof() != len(fe.Nodes()) {
			t.Fatalf("%s order %d ndof %d nodes %d", geomName(tc.geom), tc.order, fe.NDof(), len(fe.Nodes()))
		}
		if tc.geom == mesh.Triangle && tc.order == 2 && fe.NDof() != 6 {
			t.Fatalf("order-2 triangle dofs %d", fe.NDof())
		}
		if tc.geom == mesh.Triangle && tc.order == 3 && fe.NDof() != 10 {
			t.Fatalf("order-3 triangle dofs %d", fe.NDof())
		}
		if tc.geom == mesh.Segment && tc.order == 2 && fe.NDof() != 3 {
			t.Fatalf("order-2 segment dofs %d", fe.NDof())
		}
		nodes := fe.Nodes()
		if tc.geom == mesh.Segment && tc.order == 2 {
			if nodes[0][0] != 0 || nodes[1][0] != 1 || nodes[2][0] != 0.5 {
				t.Fatalf("order-2 segment nodes %v", nodes)
			}
		}
		for i, n := range nodes {
			phi := fe.CalcShape(n[0], n[1], n[2])
			sum := 0.0
			for j, v := range phi {
				want := 0.0
				if i == j {
					want = 1
				}
				near(t, v, want, 1e-12, geomName(tc.geom)+" shape")
				sum += v
			}
			near(t, sum, 1, 1e-12, "partition of unity at a node")
		}
	}
}

func TestTriangleOrder1Gradients(t *testing.T) {
	fe, err := NewH1Element(mesh.Triangle, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := [][2]float64{{-1, -1}, {1, 0}, {0, 1}}
	for _, p := range [][2]float64{{0, 0}, {1, 0}, {0, 1}, {1.0 / 3.0, 1.0 / 3.0}} {
		g := fe.CalcDShape(p[0], p[1], 0)
		phi := fe.CalcShape(p[0], p[1], 0)
		if len(g) != 3 {
			t.Fatalf("rows %d", len(g))
		}
		sum := 0.0
		var gsum [2]float64
		for i := 0; i < 3; i++ {
			near(t, phi[i], []float64{1 - p[0] - p[1], p[0], p[1]}[i], 1e-15, "phi")
			near(t, g[i][0], want[i][0], 1e-15, "dx")
			near(t, g[i][1], want[i][1], 1e-15, "dy")
			sum += phi[i]
			gsum[0] += g[i][0]
			gsum[1] += g[i][1]
		}
		near(t, sum, 1, 1e-15, "sum phi")
		near(t, gsum[0], 0, 1e-15, "sum dx")
		near(t, gsum[1], 0, 1e-15, "sum dy")
	}
}

func TestSquareOrder1Formulas(t *testing.T) {
	fe, err := NewH1Element(mesh.Square, 1)
	if err != nil {
		t.Fatal(err)
	}
	x, y := 0.25, 0.75
	phi := fe.CalcShape(x, y, 0)
	wantPhi := []float64{(1 - x) * (1 - y), x * (1 - y), x * y, (1 - x) * y}
	wantG := [][2]float64{
		{-(1 - y), -(1 - x)},
		{1 - y, -x},
		{y, x},
		{-y, 1 - x},
	}
	g := fe.CalcDShape(x, y, 0)
	var gsum [2]float64
	for i := 0; i < 4; i++ {
		near(t, phi[i], wantPhi[i], 1e-15, "square phi")
		near(t, g[i][0], wantG[i][0], 1e-15, "square dx")
		near(t, g[i][1], wantG[i][1], 1e-15, "square dy")
		gsum[0] += g[i][0]
		gsum[1] += g[i][1]
	}
	near(t, gsum[0], 0, 1e-15, "sum dx")
	near(t, gsum[1], 0, 1e-15, "sum dy")
}

func TestGradientsMatchFiniteDifference(t *testing.T) {
	cases := []struct {
		geom  mesh.Geom
		order int
		p     [3]float64
	}{
		{mesh.Segment, 1, [3]float64{0.3, 0, 0}},
		{mesh.Segment, 2, [3]float64{0.3, 0, 0}},
		{mesh.Triangle, 1, [3]float64{0.2, 0.3, 0}},
		{mesh.Triangle, 2, [3]float64{0.2, 0.25, 0}},
		{mesh.Triangle, 3, [3]float64{0.2, 0.25, 0}},
		{mesh.Square, 1, [3]float64{0.3, 0.7, 0}},
		{mesh.Square, 2, [3]float64{0.4, 0.2, 0}},
		{mesh.Tetrahedron, 1, [3]float64{0.2, 0.15, 0.1}},
		{mesh.Tetrahedron, 2, [3]float64{0.2, 0.15, 0.1}},
		{mesh.Cube, 1, [3]float64{0.2, 0.3, 0.4}},
		{mesh.Cube, 2, [3]float64{0.2, 0.3, 0.4}},
	}
	h := 1e-5
	for _, tc := range cases {
		fe, err := NewH1Element(tc.geom, tc.order)
		if err != nil {
			t.Fatal(err)
		}
		base := fe.CalcDShape(tc.p[0], tc.p[1], tc.p[2])
		plus := func(dx, dy, dz float64) []float64 {
			return fe.CalcShape(tc.p[0]+dx, tc.p[1]+dy, tc.p[2]+dz)
		}
		xp := plus(h, 0, 0)
		xm := plus(-h, 0, 0)
		yp := plus(0, h, 0)
		ym := plus(0, -h, 0)
		zp := plus(0, 0, h)
		zm := plus(0, 0, -h)
		for i := 0; i < fe.NDof(); i++ {
			fd := [3]float64{
				(xp[i] - xm[i]) / (2 * h),
				(yp[i] - ym[i]) / (2 * h),
				(zp[i] - zm[i]) / (2 * h),
			}
			for d := 0; d < fe.Dim(); d++ {
				near(t, base[i][d], fd[d], 1e-7, geomName(tc.geom)+" fd grad")
			}
		}
		phi := fe.CalcShape(tc.p[0], tc.p[1], tc.p[2])
		sum := 0.0
		gsum := make([]float64, fe.Dim())
		for i := 0; i < fe.NDof(); i++ {
			sum += phi[i]
			for d := 0; d < fe.Dim(); d++ {
				gsum[d] += base[i][d]
			}
		}
		near(t, sum, 1, 1e-12, "partition of unity")
		for d := 0; d < fe.Dim(); d++ {
			near(t, gsum[d], 0, 1e-12, "gradient sum")
		}
	}
}

func TestUnsupportedElements(t *testing.T) {
	if _, err := NewH1Element(mesh.Triangle, 4); err == nil {
		t.Fatal("order 4 triangle accepted")
	}
	if _, err := NewH1Element(mesh.Segment, 3); err == nil {
		t.Fatal("order 3 segment accepted")
	}
	if _, err := NewH1Element(mesh.Square, 3); err == nil {
		t.Fatal("order 3 square accepted")
	}
	if _, err := NewH1Element(mesh.Tetrahedron, 3); err == nil {
		t.Fatal("order 3 tet accepted")
	}
	if _, err := NewH1Element(mesh.Cube, 3); err == nil {
		t.Fatal("order 3 cube accepted")
	}
	if _, err := NewH1Element(mesh.Point, 1); err == nil {
		t.Fatal("point accepted")
	}
}

func TestTetrahedronMap(t *testing.T) {
	ref := [][3]float64{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	tr, err := NewIsoparametric(mesh.Tetrahedron, ref)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range [][3]float64{{0, 0, 0}, {1, 0, 0}, {0.2, 0.3, 0.1}, {0.25, 0.25, 0.25}} {
		J, det := tr.Jacobian(p[0], p[1], p[2])
		near(t, det, 1, 1e-14, "ref det")
		ident := [][]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
		for a := 0; a < 3; a++ {
			for b := 0; b < 3; b++ {
				near(t, J[a][b], ident[a][b], 1e-14, "ref J")
			}
		}
		got := tr.Transform(p[0], p[1], p[2])
		for a := 0; a < 3; a++ {
			near(t, got[a], p[a], 1e-14, "ref map")
		}
	}
	fe, err := NewH1Element(mesh.Tetrahedron, 1)
	if err != nil {
		t.Fatal(err)
	}
	g, det, err := tr.CalcPhysDShape(fe, 0.2, 0.1, 0.15)
	if err != nil {
		t.Fatal(err)
	}
	near(t, det, 1, 1e-14, "phys det")
	refG := fe.CalcDShape(0.2, 0.1, 0.15)
	for i := range g {
		for a := 0; a < 3; a++ {
			near(t, g[i][a], refG[i][a], 1e-14, "phys grad")
		}
	}

	scaled := [][3]float64{{0, 0, 0}, {2, 0, 0}, {0, 3, 0}, {0, 0, 4}}
	tr, err = NewIsoparametric(mesh.Tetrahedron, scaled)
	if err != nil {
		t.Fatal(err)
	}
	J, det := tr.Jacobian(0.2, 0.2, 0.2)
	near(t, det, 24, 1e-12, "scaled det")
	diag := []float64{2, 3, 4}
	for a := 0; a < 3; a++ {
		for b := 0; b < 3; b++ {
			want := 0.0
			if a == b {
				want = diag[a]
			}
			near(t, J[a][b], want, 1e-12, "scaled J")
		}
	}
	if got := tr.Transform(1, 0, 0); got != [3]float64{2, 0, 0} {
		t.Fatalf("image of e1 %v", got)
	}
	if got := tr.Transform(0, 1, 0); got != [3]float64{0, 3, 0} {
		t.Fatalf("image of e2 %v", got)
	}
	if got := tr.Transform(0, 0, 1); got != [3]float64{0, 0, 4} {
		t.Fatalf("image of e3 %v", got)
	}
	g, _, err = tr.CalcPhysDShape(fe, 0.1, 0.2, 0.3)
	if err != nil {
		t.Fatal(err)
	}
	wantG := [][]float64{
		{-0.5, -1.0 / 3.0, -0.25},
		{0.5, 0, 0},
		{0, 1.0 / 3.0, 0},
		{0, 0, 0.25},
	}
	for i := range wantG {
		for a := 0; a < 3; a++ {
			near(t, g[i][a], wantG[i][a], 1e-12, "scaled phys grad")
		}
	}
}

func TestSquareAndSegmentMaps(t *testing.T) {
	unit := [][3]float64{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}
	tr, err := NewIsoparametric(mesh.Square, unit)
	if err != nil {
		t.Fatal(err)
	}
	_, det := tr.Jacobian(0.3, 0.8, 0)
	near(t, det, 1, 1e-12, "unit square det")
	rect := [][3]float64{{0, 0, 0}, {2, 0, 0}, {2, 1, 0}, {0, 1, 0}}
	tr, err = NewIsoparametric(mesh.Square, rect)
	if err != nil {
		t.Fatal(err)
	}
	_, det = tr.Jacobian(0.4, 0.6, 0)
	near(t, det, 2, 1e-12, "rectangle det")
	got := tr.Transform(1, 1, 0)
	near(t, got[0], 2, 1e-12, "rect x")
	near(t, got[1], 1, 1e-12, "rect y")

	seg, err := NewIsoparametric(mesh.Segment, [][3]float64{{0, 0, 9}, {2, 0, 9}})
	if err != nil {
		t.Fatal(err)
	}
	near(t, seg.Weight(0.4, 0, 0), 2, 1e-15, "segment length")
}

func TestCoefficientEval(t *testing.T) {
	c := ConstantCoefficient{Value: 3}
	if c.Eval(1, 2, 3) != 3 || c.Eval(0, 0, 0) != 3 {
		t.Fatalf("constant %v", c.Eval(1, 2, 3))
	}
	f := FunctionCoefficient{F: func(x, y, z float64) float64 { return x + 2*y + 3*z }}
	near(t, f.Eval(1, 1, 1), 6, 0, "function")
	near(t, evalCoef(nil, [3]float64{4, 5, 6}, 1), 1, 0, "nil fallback")
	near(t, evalCoef(c, [3]float64{}, 1), 3, 0, "constant coef")
}

func TestJacobianInverseRoundTrip(t *testing.T) {
	// Columns (2,0,0), (1,3,0), (0,1,4). det = 24.
	nodes := [][3]float64{{0, 0, 0}, {2, 0, 0}, {1, 3, 0}, {0, 1, 4}}
	tr, err := NewIsoparametric(mesh.Tetrahedron, nodes)
	if err != nil {
		t.Fatal(err)
	}
	J, det := tr.Jacobian(0.2, 0.1, 0.1)
	near(t, det, 24, 1e-12, "det")
	flat := make([]float64, 9)
	for a := 0; a < 3; a++ {
		for b := 0; b < 3; b++ {
			flat[a*3+b] = J[a][b]
		}
	}
	inv := invert(flat, det, 3)
	for a := 0; a < 3; a++ {
		for b := 0; b < 3; b++ {
			s := 0.0
			for k := 0; k < 3; k++ {
				s += J[a][k] * inv[k*3+b]
			}
			want := 0.0
			if a == b {
				want = 1
			}
			near(t, s, want, 1e-12, "J inv")
		}
	}
}
