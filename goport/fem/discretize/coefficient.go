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

// Coefficient is a scalar function of physical (x, y, z).
// A nil Coefficient means 1 in the mass and diffusion integrators.
type Coefficient interface {
	Eval(x, y, z float64) float64
}

// ConstantCoefficient is independent of space.
type ConstantCoefficient struct {
	Value float64
}

func (c ConstantCoefficient) Eval(x, y, z float64) float64 { return c.Value }

// FunctionCoefficient evaluates F at the physical point.
type FunctionCoefficient struct {
	F func(x, y, z float64) float64
}

func (c FunctionCoefficient) Eval(x, y, z float64) float64 { return c.F(x, y, z) }

// evalCoef treats a nil coefficient as fallback (1 for mass and diffusion).
func evalCoef(q Coefficient, p [3]float64, fallback float64) float64 {
	if q == nil {
		return fallback
	}
	return q.Eval(p[0], p[1], p[2])
}
