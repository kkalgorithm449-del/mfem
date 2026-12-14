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

import "testing"

func TestMetric001Identity(t *testing.T) {
	// Column-major identity. Get_I1 = 1^2 + 0^2 + 0^2 + 1^2 = 2.
	got := Metric001([]float64{1, 0, 0, 1})
	if !closeTo(got, 2, 0) {
		t.Fatalf("Metric001(I) = %v, want 2", got)
	}

	// J = | 2 1 | stored column-major as [2, 3, 1, 4].
	//     | 3 4 |
	// ||J||_F^2 = 4 + 9 + 1 + 16 = 30.
	got = Metric001([]float64{2, 3, 1, 4})
	if !closeTo(got, 30, 0) {
		t.Fatalf("Metric001 = %v, want 30", got)
	}
}

func TestMetric001RejectsBadLength(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("short Jacobian was accepted")
		}
	}()
	Metric001([]float64{1, 0, 0})
}
