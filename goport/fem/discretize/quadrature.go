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
	"fmt"
	"math"

	"mfem.org/goport/mesh"
)

// IntegrationPoint is a quadrature node on a reference element.
// X, Y, Z are reference coordinates. Weight is the reference-element weight,
// so weights on a triangle sum to 1/2 and weights on a tetrahedron sum to 1/6.
type IntegrationPoint struct {
	X, Y, Z float64
	Weight  float64
}

// IntegrationRule is a quadrature rule. Order is the largest total degree it
// integrates exactly. Points are copied by the constructors and are not
// shared with later rules.
type IntegrationRule struct {
	Geom   mesh.Geom
	Order  int
	Points []IntegrationPoint
}

// Integrate sums Weight * f(X, Y, Z) over the reference element.
func (r IntegrationRule) Integrate(f func(x, y, z float64) float64) float64 {
	s := 0.0
	for _, p := range r.Points {
		s += p.Weight * f(p.X, p.Y, p.Z)
	}
	return s
}

// GaussLegendre returns the np-point Gauss-Legendre rule on [0, 1].
// np is 1, 2, 3, or 4. The rule is exact for degrees through 2*np-1.
// Points for np <= 3 are the literals in QuadratureFunctions1D::GaussLegendre.
// np == 4 uses that function's Newton iteration on the Legendre polynomial.
func GaussLegendre(np int) (IntegrationRule, error) {
	xs, ws, err := gaussLegendrePoints(np)
	if err != nil {
		return IntegrationRule{}, err
	}
	pts := make([]IntegrationPoint, np)
	for i := range xs {
		pts[i] = IntegrationPoint{X: xs[i], Weight: ws[i]}
	}
	return IntegrationRule{Geom: mesh.Segment, Order: 2*np - 1, Points: pts}, nil
}

// IntegrationRuleFor returns a rule that integrates total degree `order`
// exactly on the reference element. The stored Order may be higher, matching
// IntegrationRules::Get. Segment, square, and cube rules are tensor-product
// Gauss-Legendre with at most 4 points per axis. Triangle rules cover degrees
// 0 through 4. Tetrahedron rules cover degrees 0 through 2.
func IntegrationRuleFor(geom mesh.Geom, order int) (IntegrationRule, error) {
	if order < 0 {
		order = 0
	}
	switch geom {
	case mesh.Segment, mesh.Square, mesh.Cube:
		return tensorGauss(geom, order/2+1)
	case mesh.Triangle:
		return triangleRule(order)
	case mesh.Tetrahedron:
		return tetrahedronRule(order)
	default:
		return IntegrationRule{}, fmt.Errorf("discretize: no quadrature for %s", geomName(geom))
	}
}

func gaussLegendrePoints(np int) (xs, ws []float64, err error) {
	switch np {
	case 1:
		return []float64{0.5}, []float64{1}, nil
	case 2:
		return []float64{0.21132486540518711775, 0.78867513459481288225}, []float64{0.5, 0.5}, nil
	case 3:
		return []float64{0.11270166537925831148, 0.5, 0.88729833462074168852},
			[]float64{5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0}, nil
	case 4:
		return gaussLegendreNewton(4)
	default:
		return nil, nil, fmt.Errorf("discretize: Gauss-Legendre with %d points is not supported", np)
	}
}

// gaussLegendreNewton is the np >= 4 branch of QuadratureFunctions1D::GaussLegendre.
func gaussLegendreNewton(n int) (xs, ws []float64, err error) {
	m := (n + 1) / 2
	xs = make([]float64, n)
	ws = make([]float64, n)
	for i := 1; i <= m; i++ {
		z := math.Cos(math.Pi * (float64(i) - 0.25) / (float64(n) + 0.5))
		var pp, xi float64
		done := false
		converged := false
		for iter := 0; iter < 64; iter++ {
			p2 := 1.0
			p1 := z
			for j := 2; j <= n; j++ {
				p3 := p2
				p2 = p1
				fj := float64(j)
				p1 = ((2*fj-1)*z*p2 - (fj-1)*p3) / fj
			}
			pp = float64(n) * (z*p1 - p2) / (z*z - 1)
			if done {
				converged = true
				break
			}
			dz := p1 / pp
			if math.Abs(dz) < 1e-16 {
				done = true
				xi = ((1 - z) + dz) / 2
			}
			z -= dz
		}
		if !converged {
			return nil, nil, fmt.Errorf("discretize: Gauss-Legendre with %d points did not converge", n)
		}
		xs[i-1] = xi
		xs[n-i] = 1 - xi
		w := 1 / (4 * xi * (1 - xi) * pp * pp)
		ws[i-1] = w
		ws[n-i] = w
	}
	return xs, ws, nil
}

func tensorGauss(geom mesh.Geom, np int) (IntegrationRule, error) {
	xs, ws, err := gaussLegendrePoints(np)
	if err != nil {
		return IntegrationRule{}, err
	}
	dim := geomDim(geom)
	pts := make([]IntegrationPoint, 0, powInt(np, dim))
	switch dim {
	case 1:
		for i := range xs {
			pts = append(pts, IntegrationPoint{X: xs[i], Weight: ws[i]})
		}
	case 2:
		// y is slow, x is fast, matching IntegrationRule(irx, iry).
		for j := 0; j < np; j++ {
			for i := 0; i < np; i++ {
				pts = append(pts, IntegrationPoint{X: xs[i], Y: xs[j], Weight: ws[i] * ws[j]})
			}
		}
	case 3:
		for k := 0; k < np; k++ {
			for j := 0; j < np; j++ {
				for i := 0; i < np; i++ {
					pts = append(pts, IntegrationPoint{
						X: xs[i], Y: xs[j], Z: xs[k],
						Weight: ws[i] * ws[j] * ws[k],
					})
				}
			}
		}
	default:
		return IntegrationRule{}, fmt.Errorf("discretize: no tensor quadrature for %s", geomName(geom))
	}
	return IntegrationRule{Geom: geom, Order: 2*np - 1, Points: pts}, nil
}

// triangleRule follows IntegrationRules::TriangleIntegrationRule for orders <= 4.
func triangleRule(order int) (IntegrationRule, error) {
	switch {
	case order <= 1:
		return IntegrationRule{
			Geom:  mesh.Triangle,
			Order: 1,
			Points: []IntegrationPoint{{
				X: 1.0 / 3.0, Y: 1.0 / 3.0, Weight: 0.5,
			}},
		}, nil
	case order == 2:
		// AddTriPoints3(0, 1/6, 1/6): barycentric orbit of (1/6, 1/6, 2/3).
		a := 1.0 / 6.0
		b := 2.0 / 3.0
		w := 1.0 / 6.0
		return IntegrationRule{
			Geom:  mesh.Triangle,
			Order: 2,
			Points: []IntegrationPoint{
				{X: a, Y: a, Weight: w},
				{X: a, Y: b, Weight: w},
				{X: b, Y: a, Weight: w},
			},
		}, nil
	case order == 3 || order == 4:
		pts := make([]IntegrationPoint, 6)
		addTriPoints3(pts, 0, 4.45948490915964890213e-01, 1.11690794839005735906e-01)
		addTriPoints3(pts, 3, 9.15762135097707430376e-02, 5.49758718276609353870e-02)
		return IntegrationRule{Geom: mesh.Triangle, Order: 4, Points: pts}, nil
	default:
		return IntegrationRule{}, fmt.Errorf("discretize: triangle quadrature of order %d is not supported", order)
	}
}

// addTriPoints3 matches IntegrationRule::AddTriPoints3(off, a, weight).
func addTriPoints3(pts []IntegrationPoint, off int, a, weight float64) {
	b := 1 - 2*a
	pts[off+0] = IntegrationPoint{X: a, Y: a, Weight: weight}
	pts[off+1] = IntegrationPoint{X: a, Y: b, Weight: weight}
	pts[off+2] = IntegrationPoint{X: b, Y: a, Weight: weight}
}

// tetrahedronRule follows IntegrationRules::TetrahedronIntegrationRule for orders <= 2.
func tetrahedronRule(order int) (IntegrationRule, error) {
	switch {
	case order <= 1:
		return IntegrationRule{
			Geom:  mesh.Tetrahedron,
			Order: 1,
			Points: []IntegrationPoint{{
				X: 0.25, Y: 0.25, Z: 0.25, Weight: 1.0 / 6.0,
			}},
		}, nil
	case order == 2:
		// AddTetPoints4(0, a, 1/24).
		const a = 1.38196601125010531952e-01
		b := 1 - 3*a
		w := 1.0 / 24.0
		return IntegrationRule{
			Geom:  mesh.Tetrahedron,
			Order: 2,
			Points: []IntegrationPoint{
				{X: a, Y: a, Z: a, Weight: w},
				{X: a, Y: a, Z: b, Weight: w},
				{X: a, Y: b, Z: a, Weight: w},
				{X: b, Y: a, Z: a, Weight: w},
			},
		}, nil
	default:
		return IntegrationRule{}, fmt.Errorf("discretize: tetrahedron quadrature of order %d is not supported", order)
	}
}

func geomDim(g mesh.Geom) int {
	switch g {
	case mesh.Segment:
		return 1
	case mesh.Triangle, mesh.Square:
		return 2
	case mesh.Tetrahedron, mesh.Cube:
		return 3
	default:
		return 0
	}
}

func geomName(g mesh.Geom) string {
	switch g {
	case mesh.Point:
		return "point"
	case mesh.Segment:
		return "segment"
	case mesh.Triangle:
		return "triangle"
	case mesh.Square:
		return "square"
	case mesh.Tetrahedron:
		return "tetrahedron"
	case mesh.Cube:
		return "cube"
	default:
		return fmt.Sprintf("geometry %d", int(g))
	}
}

func powInt(a, b int) int {
	n := 1
	for i := 0; i < b; i++ {
		n *= a
	}
	return n
}
