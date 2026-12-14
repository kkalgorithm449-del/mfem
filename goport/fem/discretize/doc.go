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

// Package discretize ports the scalar H1 piece of MFEM's fem assembly:
// quadrature on the reference segment, triangle, square, tetrahedron, and
// cube; Lagrange bases; straight-sided isoparametric maps; H1 spaces; and
// mass, diffusion, domain and boundary loads, and isotropic elasticity
// integrators.
//
// Discontinuous L2 spaces live in goport/fem/l2. Partial assembly, TMOP,
// nonlinear forms, static condensation, and DG face terms are left to
// goport/fem/algorithms. Those omissions, and the element families and
// quadrature degrees this package does not build, are the string constants
// in unimplemented.go.
package discretize
