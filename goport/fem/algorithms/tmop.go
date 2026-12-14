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

// Metric001 evaluates TMOP metric 001 on a 2×2 column-major Jacobian.
//
// fem/tmop/metrics/001.cpp EvalW returns InvariantsEvaluator2D::Get_I1,
// and TMOP_Metric_001 in fem/tmop.hpp documents that value as |J|^2.
// Get_I1 is the squared Frobenius norm
//
//	J[0]^2 + J[1]^2 + J[2]^2 + J[3]^2
//
// with J stored column-major, so J[0], J[1] are the first column. The
// identity [1, 0, 0, 1] gives 2. The rest of the TMOP metric table is not
// evaluated.
func Metric001(J []float64) float64 {
	if len(J) != 4 {
		panic("algorithms: Metric001 wants a 2x2 column-major Jacobian")
	}
	return J[0]*J[0] + J[1]*J[1] + J[2]*J[2] + J[3]*J[3]
}
