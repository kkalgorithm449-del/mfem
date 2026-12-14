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
	"math"
	"testing"

	"mfem.org/goport/mesh"
)

func near(t *testing.T, got, want, tol float64, msg string) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Fatalf("%s: got %.16g want %.16g", msg, got, want)
	}
}

func TestGaussLegendreExact(t *testing.T) {
	for np := 1; np <= 4; np++ {
		ir, err := GaussLegendre(np)
		if err != nil {
			t.Fatal(err)
		}
		if len(ir.Points) != np {
			t.Fatalf("np %d has %d points", np, len(ir.Points))
		}
		if ir.Order != 2*np-1 {
			t.Fatalf("order %d", ir.Order)
		}
		sumW := 0.0
		for _, p := range ir.Points {
			if p.Weight <= 0 || p.X <= 0 || p.X >= 1 {
				t.Fatalf("point %+v", p)
			}
			sumW += p.Weight
		}
		near(t, sumW, 1, 1e-14, "segment weight sum")
		for k := 0; k <= 2*np-1; k++ {
			got := ir.Integrate(func(x, y, z float64) float64 {
				return math.Pow(x, float64(k))
			})
			near(t, got, 1/float64(k+1), 1e-12, "segment monomial")
		}
	}
	if _, err := GaussLegendre(0); err == nil {
		t.Fatal("np 0 accepted")
	}
	if _, err := GaussLegendre(5); err == nil {
		t.Fatal("np 5 accepted")
	}
}

func TestGaussLegendreLiterals(t *testing.T) {
	ir, err := GaussLegendre(2)
	if err != nil {
		t.Fatal(err)
	}
	if ir.Points[0].X != 0.21132486540518711775 || ir.Points[1].X != 0.78867513459481288225 {
		t.Fatalf("2-point nodes %+v", ir.Points)
	}
	if ir.Points[0].Weight != 0.5 || ir.Points[1].Weight != 0.5 {
		t.Fatalf("2-point weights %+v", ir.Points)
	}
	ir, err = GaussLegendre(3)
	if err != nil {
		t.Fatal(err)
	}
	if ir.Points[1].X != 0.5 || ir.Points[1].Weight != 4.0/9.0 {
		t.Fatalf("3-point midpoint %+v", ir.Points[1])
	}
}

func TestTensorProductRules(t *testing.T) {
	for _, order := range []int{1, 3, 5, 7} {
		np := order/2 + 1
		sq, err := IntegrationRuleFor(mesh.Square, order)
		if err != nil {
			t.Fatal(err)
		}
		if len(sq.Points) != np*np {
			t.Fatalf("square order %d has %d points", order, len(sq.Points))
		}
		got := sq.Integrate(func(x, y, z float64) float64 {
			return math.Pow(x, float64(order)) * math.Pow(y, float64(order))
		})
		want := 1 / float64(order+1) / float64(order+1)
		near(t, got, want, 1e-12, "square monomial")
		near(t, sq.Integrate(func(x, y, z float64) float64 { return 1 }), 1, 1e-12, "square area")

		cb, err := IntegrationRuleFor(mesh.Cube, order)
		if err != nil {
			t.Fatal(err)
		}
		if len(cb.Points) != np*np*np {
			t.Fatalf("cube order %d has %d points", order, len(cb.Points))
		}
		got = cb.Integrate(func(x, y, z float64) float64 {
			return math.Pow(x, float64(order))
		})
		near(t, got, 1/float64(order+1), 1e-12, "cube monomial")
		near(t, cb.Integrate(func(x, y, z float64) float64 { return 1 }), 1, 1e-12, "cube volume")
	}
	// 2-point tensor nodes match the example-1 square rule.
	sq, err := IntegrationRuleFor(mesh.Square, 3)
	if err != nil {
		t.Fatal(err)
	}
	h := 1.0 / (2 * math.Sqrt(3))
	n0, n1 := 0.5-h, 0.5+h
	want := [][2]float64{{n0, n0}, {n1, n0}, {n0, n1}, {n1, n1}}
	if len(sq.Points) != 4 {
		t.Fatalf("points %d", len(sq.Points))
	}
	for i, p := range sq.Points {
		near(t, p.X, want[i][0], 1e-14, "square x")
		near(t, p.Y, want[i][1], 1e-14, "square y")
		near(t, p.Weight, 0.25, 1e-14, "square weight")
	}
}

func TestTriangleCentroid(t *testing.T) {
	for _, order := range []int{0, 1} {
		ir, err := IntegrationRuleFor(mesh.Triangle, order)
		if err != nil {
			t.Fatal(err)
		}
		if len(ir.Points) != 1 {
			t.Fatalf("order %d points %d", order, len(ir.Points))
		}
		p := ir.Points[0]
		near(t, p.X, 1.0/3.0, 0, "centroid x")
		near(t, p.Y, 1.0/3.0, 0, "centroid y")
		near(t, p.Weight, 0.5, 0, "centroid weight")
		near(t, ir.Integrate(func(x, y, z float64) float64 { return 1 }), 0.5, 1e-15, "area")
		near(t, ir.Integrate(func(x, y, z float64) float64 { return x }), 1.0/6.0, 1e-15, "int x")
		near(t, ir.Integrate(func(x, y, z float64) float64 { return y }), 1.0/6.0, 1e-15, "int y")
	}
}

func TestTriangleQuadraticRule(t *testing.T) {
	ir, err := IntegrationRuleFor(mesh.Triangle, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(ir.Points) != 3 || ir.Order != 2 {
		t.Fatalf("rule %+v", ir)
	}
	a, b, w := 1.0/6.0, 2.0/3.0, 1.0/6.0
	want := []IntegrationPoint{
		{X: a, Y: a, Weight: w},
		{X: a, Y: b, Weight: w},
		{X: b, Y: a, Weight: w},
	}
	for i, p := range ir.Points {
		near(t, p.X, want[i].X, 0, "x")
		near(t, p.Y, want[i].Y, 0, "y")
		near(t, p.Weight, want[i].Weight, 0, "w")
	}
	// ∫ λ2^i λ3^j = i! j! / (i+j+2)! on the reference triangle.
	monomials := []struct {
		i, j int
		want float64
	}{
		{0, 0, 0.5},
		{1, 0, 1.0 / 6.0},
		{0, 1, 1.0 / 6.0},
		{2, 0, 1.0 / 12.0},
		{0, 2, 1.0 / 12.0},
		{1, 1, 1.0 / 24.0},
	}
	for _, m := range monomials {
		got := ir.Integrate(func(x, y, z float64) float64 {
			return math.Pow(x, float64(m.i)) * math.Pow(y, float64(m.j))
		})
		near(t, got, m.want, 1e-14, "quadratic monomial")
	}
}

func TestTriangleOrder4Rule(t *testing.T) {
	ir, err := IntegrationRuleFor(mesh.Triangle, 4)
	if err != nil {
		t.Fatal(err)
	}
	if len(ir.Points) != 6 || ir.Order != 4 {
		t.Fatalf("rule order %d n %d", ir.Order, len(ir.Points))
	}
	near(t, ir.Integrate(func(x, y, z float64) float64 { return 1 }), 0.5, 1e-14, "area")
	// ∫ x^4 = 4! / 6! = 1/30. ∫ x^2 y^2 = 2! 2! / 6! = 1/180.
	near(t, ir.Integrate(func(x, y, z float64) float64 { return x * x * x * x }), 1.0/30.0, 1e-12, "x^4")
	near(t, ir.Integrate(func(x, y, z float64) float64 { return x * x * y * y }), 1.0/180.0, 1e-12, "x^2 y^2")
	if _, err := IntegrationRuleFor(mesh.Triangle, 7); err == nil {
		t.Fatal("order 7 accepted")
	}
}

func TestTriangleOrder6Rule(t *testing.T) {
	for _, order := range []int{5, 6} {
		ir, err := IntegrationRuleFor(mesh.Triangle, order)
		if err != nil {
			t.Fatal(err)
		}
		if len(ir.Points) != 12 || ir.Order != 6 {
			t.Fatalf("order %d rule order %d n %d", order, ir.Order, len(ir.Points))
		}
		near(t, ir.Integrate(func(x, y, z float64) float64 { return 1 }), 0.5, 1e-14, "area")
		// ∫ x^6 = 6! / 8! = 1/56.
		near(t, ir.Integrate(func(x, y, z float64) float64 { return x * x * x * x * x * x }), 1.0/56.0, 1e-12, "x^6")
	}
}

func TestTetrahedronRules(t *testing.T) {
	ir, err := IntegrationRuleFor(mesh.Tetrahedron, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(ir.Points) != 1 {
		t.Fatalf("points %d", len(ir.Points))
	}
	p := ir.Points[0]
	near(t, p.X, 0.25, 0, "x")
	near(t, p.Y, 0.25, 0, "y")
	near(t, p.Z, 0.25, 0, "z")
	near(t, p.Weight, 1.0/6.0, 0, "weight")
	near(t, ir.Integrate(func(x, y, z float64) float64 { return 1 }), 1.0/6.0, 1e-15, "volume")
	near(t, ir.Integrate(func(x, y, z float64) float64 { return x }), 1.0/24.0, 1e-15, "int x")

	ir, err = IntegrationRuleFor(mesh.Tetrahedron, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(ir.Points) != 4 {
		t.Fatalf("order 2 points %d", len(ir.Points))
	}
	near(t, ir.Integrate(func(x, y, z float64) float64 { return 1 }), 1.0/6.0, 1e-14, "volume")
	// ∫ x^2 = 2! / 5! = 1/60.
	near(t, ir.Integrate(func(x, y, z float64) float64 { return x * x }), 1.0/60.0, 1e-12, "x^2")
	near(t, ir.Integrate(func(x, y, z float64) float64 { return x * y }), 1.0/120.0, 1e-12, "xy")
	ir, err = IntegrationRuleFor(mesh.Tetrahedron, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(ir.Points) != 8 {
		t.Fatalf("order 3 points %d", len(ir.Points))
	}
	near(t, ir.Integrate(func(x, y, z float64) float64 { return x * x * x }), 1.0/120.0, 1e-12, "x^3")
	if _, err := IntegrationRuleFor(mesh.Tetrahedron, 6); err == nil {
		t.Fatal("order 6 accepted")
	}
}
