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

// Package golden checks nodal values against the analytic example-1 oracle
// documented in docs/GOLDEN.md.
package golden

import "math"

// Near reports whether got and want differ by at most tol.
// tol is an absolute tolerance. A NaN result is not near.
func Near(got, want, tol float64) bool {
	return math.Abs(got-want) <= tol
}
