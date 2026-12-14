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

import "fmt"

// Errorf formats an error message and returns it.
// mfem_error in general/error.cpp prints the message and aborts the process.
// Library code here returns the error so the caller can decide what to do.
func Errorf(format string, args ...any) error {
	return fmt.Errorf(format, args...)
}
