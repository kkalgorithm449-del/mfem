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

package mixed

func divFD(u func(x, y float64) [2]float64, x, y, h float64) float64 {
	dux := (u(x+h, y)[0] - u(x-h, y)[0]) / (2 * h)
	duy := (u(x, y+h)[1] - u(x, y-h)[1]) / (2 * h)
	return dux + duy
}

func curlFD(u func(x, y float64) [2]float64, x, y, h float64) float64 {
	duyDx := (u(x+h, y)[1] - u(x-h, y)[1]) / (2 * h)
	duxDy := (u(x, y+h)[0] - u(x, y-h)[0]) / (2 * h)
	return duyDx - duxDy
}
