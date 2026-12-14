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

// integrateElement visits quadrature points for a scalar element integral.
// wdet is Weight * det(J), signed. g is nil unless needGrad is set.
func integrateElement(fe *FiniteElement, T *IsoparametricTransformation, order int, needGrad bool, body func(phi []float64, g [][]float64, wdet float64, phys [3]float64) error) error {
	if fe == nil || T == nil {
		return fmt.Errorf("discretize: element or transformation is nil")
	}
	if fe.dim != T.fe.dim {
		return fmt.Errorf("discretize: element dimension %d does not match map dimension %d", fe.dim, T.fe.dim)
	}
	ir, err := IntegrationRuleFor(fe.geom, order)
	if err != nil {
		return err
	}
	for _, ip := range ir.Points {
		phi := make([]float64, fe.ndof)
		fe.evalShape(ip.X, ip.Y, ip.Z, phi)
		var g [][]float64
		var det float64
		if needGrad {
			g, det, err = T.CalcPhysDShape(fe, ip.X, ip.Y, ip.Z)
			if err != nil {
				return err
			}
		} else {
			det = T.Weight(ip.X, ip.Y, ip.Z)
			if !detOK(det) {
				return fmt.Errorf("discretize: singular Jacobian")
			}
		}
		if err := body(phi, g, ip.Weight*det, T.Transform(ip.X, ip.Y, ip.Z)); err != nil {
			return err
		}
	}
	return nil
}

// orderGrad matches IsoparametricTransformation::OrderGrad when the geometry
// and solution spaces are both Pk or both Qk.
func orderGrad(T *IsoparametricTransformation, fe *FiniteElement) int {
	k := T.fe.order
	l := fe.order
	d := fe.dim
	if fe.tensor {
		return k*(d-1) + (l - 1)
	}
	return (k-1)*(d-1) + (l - 1)
}

func massOrder(fe *FiniteElement, T *IsoparametricTransformation) int {
	return 2*fe.order + T.OrderW()
}

func diffusionOrder(fe *FiniteElement) int {
	if fe.tensor {
		return 2*fe.order + fe.dim - 1
	}
	o := 2*fe.order - 2
	if o < 0 {
		return 0
	}
	return o
}
