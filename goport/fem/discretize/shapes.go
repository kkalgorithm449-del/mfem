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

	"mfem.org/goport/mesh"
)

// kind selects the closed-form basis in fem/fe/fe_fixed_order.cpp.
type kind int

const (
	kindSeg1 kind = iota
	kindTri1
	kindTri2
	kindQuad1
	kindQuad2
	kindTet1
	kindTet2
	kindHex1
	kindHex2
	kindSeg2
	kindTri3
)

// FiniteElement is a scalar H1 Lagrange element on a reference geometry.
// Triangle and tetrahedron bases are Pk. Square and cube bases are Qk.
// Segment bases are Pk. Node order matches the fixed-order elements:
// vertices, then edge nodes in Geometry::Constants edge order, then face
// nodes, then the interior node. Order-2 edges contribute one midpoint.
// Order-3 triangle edges contribute two nodes, then one bubble.
type FiniteElement struct {
	geom   mesh.Geom
	order  int
	dim    int
	ndof   int
	tensor bool
	kind   kind
	nodes  [][3]float64
}

// NewH1Element builds a Lagrange element. Supported pairs are segment orders
// 1 and 2, triangle orders 1, 2, and 3, square orders 1 and 2, tetrahedron
// orders 1 and 2, and cube orders 1 and 2.
func NewH1Element(geom mesh.Geom, order int) (*FiniteElement, error) {
	switch geom {
	case mesh.Segment:
		switch order {
		case 1:
			return &FiniteElement{
				geom: geom, order: 1, dim: 1, ndof: 2, kind: kindSeg1,
				nodes: [][3]float64{{0, 0, 0}, {1, 0, 0}},
			}, nil
		case 2:
			return &FiniteElement{
				geom: geom, order: 2, dim: 1, ndof: 3, kind: kindSeg2,
				nodes: [][3]float64{{0, 0, 0}, {1, 0, 0}, {0.5, 0, 0}},
			}, nil
		default:
			return nil, fmt.Errorf("discretize: H1 segment order %d is not supported", order)
		}
	case mesh.Triangle:
		switch order {
		case 1:
			return &FiniteElement{
				geom: geom, order: 1, dim: 2, ndof: 3, kind: kindTri1,
				nodes: [][3]float64{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
			}, nil
		case 2:
			return &FiniteElement{
				geom: geom, order: 2, dim: 2, ndof: 6, kind: kindTri2,
				nodes: [][3]float64{
					{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
					{0.5, 0, 0}, {0.5, 0.5, 0}, {0, 0.5, 0},
				},
			}, nil
		case 3:
			return &FiniteElement{
				geom: geom, order: 3, dim: 2, ndof: 10, kind: kindTri3,
				nodes: [][3]float64{
					{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
					{1.0 / 3.0, 0, 0}, {2.0 / 3.0, 0, 0},
					{2.0 / 3.0, 1.0 / 3.0, 0}, {1.0 / 3.0, 2.0 / 3.0, 0},
					{0, 2.0 / 3.0, 0}, {0, 1.0 / 3.0, 0},
					{1.0 / 3.0, 1.0 / 3.0, 0},
				},
			}, nil
		default:
			return nil, fmt.Errorf("discretize: H1 triangle order %d is not supported", order)
		}
	case mesh.Square:
		switch order {
		case 1:
			return &FiniteElement{
				geom: geom, order: 1, dim: 2, ndof: 4, tensor: true, kind: kindQuad1,
				nodes: [][3]float64{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
			}, nil
		case 2:
			return &FiniteElement{
				geom: geom, order: 2, dim: 2, ndof: 9, tensor: true, kind: kindQuad2,
				nodes: [][3]float64{
					{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
					{0.5, 0, 0}, {1, 0.5, 0}, {0.5, 1, 0}, {0, 0.5, 0},
					{0.5, 0.5, 0},
				},
			}, nil
		default:
			return nil, fmt.Errorf("discretize: H1 square order %d is not supported", order)
		}
	case mesh.Tetrahedron:
		switch order {
		case 1:
			return &FiniteElement{
				geom: geom, order: 1, dim: 3, ndof: 4, kind: kindTet1,
				nodes: [][3]float64{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
			}, nil
		case 2:
			return &FiniteElement{
				geom: geom, order: 2, dim: 3, ndof: 10, kind: kindTet2,
				nodes: [][3]float64{
					{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
					{0.5, 0, 0}, {0, 0.5, 0}, {0, 0, 0.5},
					{0.5, 0.5, 0}, {0.5, 0, 0.5}, {0, 0.5, 0.5},
				},
			}, nil
		default:
			return nil, fmt.Errorf("discretize: H1 tetrahedron order %d is not supported", order)
		}
	case mesh.Cube:
		switch order {
		case 1:
			return &FiniteElement{
				geom: geom, order: 1, dim: 3, ndof: 8, tensor: true, kind: kindHex1,
				nodes: [][3]float64{
					{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
					{0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
				},
			}, nil
		case 2:
			return &FiniteElement{
				geom: geom, order: 2, dim: 3, ndof: 27, tensor: true, kind: kindHex2,
				nodes: hex2NodeCoords(),
			}, nil
		default:
			return nil, fmt.Errorf("discretize: H1 cube order %d is not supported", order)
		}
	default:
		return nil, fmt.Errorf("discretize: H1 %s is not supported", geomName(geom))
	}
}

func (e *FiniteElement) Geom() mesh.Geom { return e.geom }

func (e *FiniteElement) Order() int { return e.order }

func (e *FiniteElement) Dim() int { return e.dim }

func (e *FiniteElement) NDof() int { return e.ndof }

// Nodes returns a copy of the reference nodes, in basis order.
func (e *FiniteElement) Nodes() [][3]float64 {
	out := make([][3]float64, len(e.nodes))
	copy(out, e.nodes)
	return out
}

// CalcShape returns the basis values at a reference point.
func (e *FiniteElement) CalcShape(x, y, z float64) []float64 {
	phi := make([]float64, e.ndof)
	e.evalShape(x, y, z, phi)
	return phi
}

// CalcDShape returns reference gradients. Row i is ∂φ_i/∂ξ, length Dim.
func (e *FiniteElement) CalcDShape(x, y, z float64) [][]float64 {
	raw := make([]float64, e.ndof*e.dim)
	e.evalDShape(x, y, z, raw)
	out := make([][]float64, e.ndof)
	for i := 0; i < e.ndof; i++ {
		row := make([]float64, e.dim)
		copy(row, raw[i*e.dim:(i+1)*e.dim])
		out[i] = row
	}
	return out
}

func (e *FiniteElement) evalShape(x, y, z float64, phi []float64) {
	switch e.kind {
	case kindSeg1:
		phi[0] = 1 - x
		phi[1] = x
	case kindSeg2:
		evalSeg2Shape(x, phi)
	case kindTri1:
		phi[0] = 1 - x - y
		phi[1] = x
		phi[2] = y
	case kindTri2:
		l1 := 1 - x - y
		l2 := x
		l3 := y
		phi[0] = l1 * (2*l1 - 1)
		phi[1] = l2 * (2*l2 - 1)
		phi[2] = l3 * (2*l3 - 1)
		phi[3] = 4 * l1 * l2
		phi[4] = 4 * l2 * l3
		phi[5] = 4 * l3 * l1
	case kindTri3:
		evalTri3Shape(x, y, phi)
	case kindQuad1:
		phi[0] = (1 - x) * (1 - y)
		phi[1] = x * (1 - y)
		phi[2] = x * y
		phi[3] = (1 - x) * y
	case kindQuad2:
		evalQuad2Shape(x, y, phi)
	case kindTet1:
		phi[0] = 1 - x - y - z
		phi[1] = x
		phi[2] = y
		phi[3] = z
	case kindTet2:
		evalTet2Shape(x, y, z, phi)
	case kindHex1:
		ox, oy, oz := 1-x, 1-y, 1-z
		phi[0] = ox * oy * oz
		phi[1] = x * oy * oz
		phi[2] = x * y * oz
		phi[3] = ox * y * oz
		phi[4] = ox * oy * z
		phi[5] = x * oy * z
		phi[6] = x * y * z
		phi[7] = ox * y * z
	case kindHex2:
		evalHex2Shape(x, y, z, phi)
	default:
		panic("discretize: unknown element kind")
	}
}

func (e *FiniteElement) evalDShape(x, y, z float64, d []float64) {
	switch e.kind {
	case kindSeg1:
		d[0] = -1
		d[1] = 1
	case kindSeg2:
		evalSeg2Grad(x, d)
	case kindTri1:
		d[0], d[1] = -1, -1
		d[2], d[3] = 1, 0
		d[4], d[5] = 0, 1
	case kindTri2:
		// Quad2DFiniteElement::CalcDShape.
		d[0] = 4*(x+y) - 3
		d[1] = d[0]
		d[2] = 4*x - 1
		d[3] = 0
		d[4] = 0
		d[5] = 4*y - 1
		d[6] = -4 * (2*x + y - 1)
		d[7] = -4 * x
		d[8] = 4 * y
		d[9] = 4 * x
		d[10] = -4 * y
		d[11] = -4 * (x + 2*y - 1)
	case kindTri3:
		evalTri3Grad(x, y, d)
	case kindQuad1:
		d[0] = -(1 - y)
		d[1] = -(1 - x)
		d[2] = 1 - y
		d[3] = -x
		d[4] = y
		d[5] = x
		d[6] = -y
		d[7] = 1 - x
	case kindQuad2:
		evalQuad2Grad(x, y, d)
	case kindTet1:
		d[0], d[1], d[2] = -1, -1, -1
		d[3], d[4], d[5] = 1, 0, 0
		d[6], d[7], d[8] = 0, 1, 0
		d[9], d[10], d[11] = 0, 0, 1
	case kindTet2:
		evalTet2Grad(x, y, z, d)
	case kindHex1:
		evalHex1Grad(x, y, z, d)
	case kindHex2:
		evalHex2Grad(x, y, z, d)
	default:
		panic("discretize: unknown element kind")
	}
}

// evalSeg2Shape is Quad1DFiniteElement::CalcShape.
func evalSeg2Shape(x float64, phi []float64) {
	l1 := 1 - x
	l2 := x
	l3 := 2*x - 1
	phi[0] = l1 * (-l3)
	phi[1] = l2 * l3
	phi[2] = 4 * l1 * l2
}

// evalSeg2Grad is Quad1DFiniteElement::CalcDShape.
func evalSeg2Grad(x float64, d []float64) {
	d[0] = 4*x - 3
	d[1] = 4*x - 1
	d[2] = 4 - 8*x
}

// evalTri3Shape is Cubic2DFiniteElement::CalcShape.
func evalTri3Shape(x, y float64, phi []float64) {
	l1 := -1 + x + y
	lx := -1 + 3*x
	ly := -1 + 3*y
	phi[0] = -0.5 * l1 * (3*l1 + 1) * (3*l1 + 2)
	phi[1] = 0.5 * x * (lx - 1) * lx
	phi[2] = 0.5 * y * (-1 + ly) * ly
	phi[3] = 4.5 * x * l1 * (3*l1 + 1)
	phi[4] = -4.5 * x * lx * l1
	phi[5] = 4.5 * x * lx * y
	phi[6] = 4.5 * x * y * ly
	phi[7] = -4.5 * y * l1 * ly
	phi[8] = 4.5 * y * l1 * (1 + 3*l1)
	phi[9] = -27 * x * y * l1
}

// evalTri3Grad is Cubic2DFiniteElement::CalcDShape.
func evalTri3Grad(x, y float64, d []float64) {
	set := func(i int, dx, dy float64) {
		d[2*i] = dx
		d[2*i+1] = dy
	}
	v0 := 0.5 * (-11 + 36*y - 9*(x*(-4+3*x)+6*x*y+3*y*y))
	set(0, v0, v0)
	set(1, 1+4.5*x*(-2+3*x), 0)
	set(2, 0, 1+4.5*y*(-2+3*y))
	set(3, 4.5*(2+9*x*x-5*y+3*y*y+2*x*(-5+6*y)), 4.5*x*(-5+6*x+6*y))
	set(4, -4.5*(1-y+x*(-8+9*x+6*y)), 4.5*(1-3*x)*x)
	set(5, 4.5*(-1+6*x)*y, 4.5*x*(-1+3*x))
	set(6, 4.5*y*(-1+3*y), 4.5*x*(-1+6*y))
	set(7, 4.5*(1-3*y)*y, -4.5*(1+x*(-1+6*y)+y*(-8+9*y)))
	set(8, 4.5*y*(-5+6*x+6*y), 4.5*(2+3*x*x+y*(-10+9*y)+x*(-5+12*y)))
	set(9, -27*y*(-1+2*x+y), -27*x*(-1+x+2*y))
}

// evalQuad2Shape is BiQuad2DFiniteElement::CalcShape.
func evalQuad2Shape(x, y float64, phi []float64) {
	l1x := (x - 1) * (2*x - 1)
	l2x := 4 * x * (1 - x)
	l3x := x * (2*x - 1)
	l1y := (y - 1) * (2*y - 1)
	l2y := 4 * y * (1 - y)
	l3y := y * (2*y - 1)
	phi[0] = l1x * l1y
	phi[4] = l2x * l1y
	phi[1] = l3x * l1y
	phi[7] = l1x * l2y
	phi[8] = l2x * l2y
	phi[5] = l3x * l2y
	phi[3] = l1x * l3y
	phi[6] = l2x * l3y
	phi[2] = l3x * l3y
}

// evalQuad2Grad is BiQuad2DFiniteElement::CalcDShape.
// d is packed as (∂φ_i/∂x, ∂φ_i/∂y).
func evalQuad2Grad(x, y float64, d []float64) {
	l1x := (x - 1) * (2*x - 1)
	l2x := 4 * x * (1 - x)
	l3x := x * (2*x - 1)
	l1y := (y - 1) * (2*y - 1)
	l2y := 4 * y * (1 - y)
	l3y := y * (2*y - 1)
	d1x := 4*x - 3
	d2x := 4 - 8*x
	d3x := 4*x - 1
	d1y := 4*y - 3
	d2y := 4 - 8*y
	d3y := 4*y - 1
	set := func(i int, dx, dy float64) {
		d[2*i] = dx
		d[2*i+1] = dy
	}
	set(0, d1x*l1y, l1x*d1y)
	set(4, d2x*l1y, l2x*d1y)
	set(1, d3x*l1y, l3x*d1y)
	set(7, d1x*l2y, l1x*d2y)
	set(8, d2x*l2y, l2x*d2y)
	set(5, d3x*l2y, l3x*d2y)
	set(3, d1x*l3y, l1x*d3y)
	set(6, d2x*l3y, l2x*d3y)
	set(2, d3x*l3y, l3x*d3y)
}

// evalHex1Grad is TriLinear3DFiniteElement::CalcDShape.
func evalHex1Grad(x, y, z float64, d []float64) {
	ox, oy, oz := 1-x, 1-y, 1-z
	set := func(i int, dx, dy, dz float64) {
		d[3*i] = dx
		d[3*i+1] = dy
		d[3*i+2] = dz
	}
	set(0, -oy*oz, -ox*oz, -ox*oy)
	set(1, oy*oz, -x*oz, -x*oy)
	set(2, y*oz, x*oz, -x*y)
	set(3, -y*oz, ox*oz, -ox*y)
	set(4, -oy*z, -ox*z, ox*oy)
	set(5, oy*z, -x*z, x*oy)
	set(6, y*z, x*z, x*y)
	set(7, -y*z, ox*z, ox*y)
}

// evalTet2Shape is Quadratic3DFiniteElement::CalcShape.
func evalTet2Shape(x, y, z float64, phi []float64) {
	l0 := 1 - x - y - z
	l1, l2, l3 := x, y, z
	phi[0] = l0 * (2*l0 - 1)
	phi[1] = l1 * (2*l1 - 1)
	phi[2] = l2 * (2*l2 - 1)
	phi[3] = l3 * (2*l3 - 1)
	phi[4] = 4 * l0 * l1
	phi[5] = 4 * l0 * l2
	phi[6] = 4 * l0 * l3
	phi[7] = 4 * l1 * l2
	phi[8] = 4 * l1 * l3
	phi[9] = 4 * l2 * l3
}

// evalTet2Grad is Quadratic3DFiniteElement::CalcDShape.
func evalTet2Grad(x, y, z float64, d []float64) {
	l0 := 1 - x - y - z
	set := func(i int, dx, dy, dz float64) {
		d[3*i] = dx
		d[3*i+1] = dy
		d[3*i+2] = dz
	}
	v0 := 1 - 4*l0
	set(0, v0, v0, v0)
	set(1, -1+4*x, 0, 0)
	set(2, 0, -1+4*y, 0)
	set(3, 0, 0, -1+4*z)
	set(4, 4*(l0-x), -4*x, -4*x)
	set(5, -4*y, 4*(l0-y), -4*y)
	set(6, -4*z, -4*z, 4*(l0-z))
	set(7, 4*y, 4*x, 0)
	set(8, 4*z, 0, 4*x)
	set(9, 0, 4*z, 4*y)
}

// hex2NodeCoords is RefinedTriLinear3DFiniteElement node order: vertices,
// Geometry::Constants cube edges, face midpoints, then the element center.
func hex2NodeCoords() [][3]float64 {
	return [][3]float64{
		{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
		{0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
		{0.5, 0, 0}, {1, 0.5, 0}, {0.5, 1, 0}, {0, 0.5, 0},
		{0.5, 0, 1}, {1, 0.5, 1}, {0.5, 1, 1}, {0, 0.5, 1},
		{0, 0, 0.5}, {1, 0, 0.5}, {1, 1, 0.5}, {0, 1, 0.5},
		{0.5, 0.5, 0}, {0.5, 0, 0.5}, {1, 0.5, 0.5}, {0.5, 1, 0.5}, {0, 0.5, 0.5},
		{0.5, 0.5, 1},
		{0.5, 0.5, 0.5},
	}
}

var hex2LexToDof = buildHex2LexToDof()

func buildHex2LexToDof() [27]int {
	nodes := hex2NodeCoords()
	var perm [27]int
	for d, n := range nodes {
		i := int(n[0]*2 + 0.5)
		j := int(n[1]*2 + 0.5)
		k := int(n[2]*2 + 0.5)
		lex := k*9 + j*3 + i
		perm[lex] = d
	}
	return perm
}

func lagrange1DQ2(t float64, i int) float64 {
	switch i {
	case 0:
		return (t - 1) * (2*t - 1)
	case 1:
		return 4 * t * (1 - t)
	case 2:
		return t * (2*t - 1)
	default:
		panic("discretize: bad tensor index")
	}
}

func dLagrange1DQ2(t float64, i int) float64 {
	switch i {
	case 0:
		return 4*t - 3
	case 1:
		return 4 - 8*t
	case 2:
		return 4*t - 1
	default:
		panic("discretize: bad tensor index")
	}
}

// evalHex2Shape is a tensor product of quadratic Lagrange nodes on {0, 1/2, 1}.
func evalHex2Shape(x, y, z float64, phi []float64) {
	var tensor [27]float64
	for k := 0; k < 3; k++ {
		lz := lagrange1DQ2(z, k)
		for j := 0; j < 3; j++ {
			ly := lagrange1DQ2(y, j)
			for i := 0; i < 3; i++ {
				lex := k*9 + j*3 + i
				tensor[lex] = lagrange1DQ2(x, i) * ly * lz
			}
		}
	}
	for lex := 0; lex < 27; lex++ {
		phi[hex2LexToDof[lex]] = tensor[lex]
	}
}

func evalHex2Grad(x, y, z float64, d []float64) {
	for lex := 0; lex < 27; lex++ {
		k := lex / 9
		j := (lex / 3) % 3
		i := lex % 3
		lx := lagrange1DQ2(x, i)
		ly := lagrange1DQ2(y, j)
		lz := lagrange1DQ2(z, k)
		dlx := dLagrange1DQ2(x, i)
		dly := dLagrange1DQ2(y, j)
		dlz := dLagrange1DQ2(z, k)
		dof := hex2LexToDof[lex]
		d[3*dof] = dlx * ly * lz
		d[3*dof+1] = lx * dly * lz
		d[3*dof+2] = lx * ly * dlz
	}
}
