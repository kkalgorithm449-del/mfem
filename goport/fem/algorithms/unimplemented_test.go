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

func TestUnimplementedList(t *testing.T) {
	if !Ready {
		t.Fatal("Ready is false")
	}
	need := []string{
		SkipNonlinearForm,
		SkipNonlinearFormExt,
		SkipEstimators,
		SkipTransfer,
		SkipRestriction,
		SkipTMOPHeader,
		SkipTMOPMetric002,
		SkipQuadInterpolator,
		SkipQuadInterpolatorFace,
		SkipMultigrid,
		SkipDGMassInv,
		SkipDGMassInvKernels,
		SkipLibCEED,
		SkipGSLIB,
		SkipMoonolithTransfer,
	}
	have := map[string]int{}
	for _, name := range Unimplemented {
		if name == "" {
			t.Fatal("empty unimplemented filename")
		}
		have[name]++
	}
	if len(have) != len(Unimplemented) {
		t.Fatalf("unimplemented list has %d duplicate names", len(Unimplemented)-len(have))
	}
	for _, name := range need {
		if have[name] != 1 {
			t.Fatalf("unimplemented list missing %s", name)
		}
	}
	for _, kept := range []string{
		"fem/staticcond.cpp",
		"fem/staticcond.hpp",
		"fem/tmop/metrics/001.cpp",
	} {
		if have[kept] != 0 {
			t.Fatalf("%s is listed as unimplemented", kept)
		}
	}
}
