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

package general

// ForAll calls fn(i) for each i in [0, n). It is the CPU body of mfem::forall
// in general/forall.hpp. CUDA, HIP, OCCA, and RAJA launches are not provided;
// those names are listed in Unimplemented.
func ForAll(n int, fn func(i int)) {
	if fn == nil || n <= 0 {
		return
	}
	for i := 0; i < n; i++ {
		fn(i)
	}
}
