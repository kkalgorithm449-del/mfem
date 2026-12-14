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

import "fmt"

// VectorCoefficient is a 3-vector function of physical (x, y, z) and time.
type VectorCoefficient interface {
	Eval(x, y, z, t float64) [3]float64
}

// ConstantVector is independent of space and time.
type ConstantVector struct {
	Value [3]float64
}

func (c ConstantVector) Eval(x, y, z, t float64) [3]float64 { return c.Value }

// FunctionVector evaluates F at the physical point and time.
type FunctionVector struct {
	F func(x, y, z, t float64) [3]float64
}

func (c FunctionVector) Eval(x, y, z, t float64) [3]float64 { return c.F(x, y, z, t) }

// TimedCoefficient is a scalar function of physical (x, y, z) and time.
type TimedCoefficient struct {
	F func(x, y, z, t float64) float64
}

func (c TimedCoefficient) Eval(x, y, z, t float64) float64 { return c.F(x, y, z, t) }

// AssembleVectorDomainLoad integrates Q against the order-1 triangle Lagrange
// shapes on one straight triangle. Entry 3*k+i is ∫ Q_k(x, t) φ_i det(J) dξ.
// The quadrature order is 2, matching DomainLFIntegrator.
func AssembleVectorDomainLoad(T *IsoparametricTransformation, Q VectorCoefficient, t float64) ([]float64, error) {
	fe, err := order1TriangleFE(T)
	if err != nil {
		return nil, err
	}
	if Q == nil {
		return nil, fmt.Errorf("discretize: vector domain load coefficient is nil")
	}
	const vdim = 3
	out := make([]float64, fe.ndof*vdim)
	err = integrateElement(fe, T, 2*fe.order, false, func(phi []float64, _ [][]float64, wdet float64, phys [3]float64) error {
		val := Q.Eval(phys[0], phys[1], phys[2], t)
		for k := 0; k < vdim; k++ {
			cf := wdet * val[k]
			base := fe.ndof * k
			for s := range phi {
				out[base+s] += cf * phi[s]
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// AssembleTimedDomainLoad integrates q against the order-1 triangle Lagrange
// shapes on one straight triangle. Entry i is ∫ q(x, t) φ_i det(J) dξ.
// The quadrature order is 2, matching DomainLFIntegrator.
func AssembleTimedDomainLoad(T *IsoparametricTransformation, q TimedCoefficient, t float64) ([]float64, error) {
	fe, err := order1TriangleFE(T)
	if err != nil {
		return nil, err
	}
	if q.F == nil {
		return nil, fmt.Errorf("discretize: timed domain load coefficient is nil")
	}
	out := make([]float64, fe.ndof)
	err = integrateElement(fe, T, 2*fe.order, false, func(phi []float64, _ [][]float64, wdet float64, phys [3]float64) error {
		w := wdet * q.Eval(phys[0], phys[1], phys[2], t)
		for i := range phi {
			out[i] += w * phi[i]
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// order1TriangleFE returns the map's order-1 triangle basis. Those shapes are
// the Lagrange element built by NewH1Element for a triangle of order 1.
func order1TriangleFE(T *IsoparametricTransformation) (*FiniteElement, error) {
	if T == nil || T.fe == nil || T.fe.kind != kindTri1 {
		return nil, fmt.Errorf("discretize: domain load requires an order-1 triangle")
	}
	return T.fe, nil
}
