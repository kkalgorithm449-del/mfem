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

// Package l2 is a discontinuous Lagrange space on triangles and the DG
// advection operator from MFEM example 9.
//
// Example 9 solves du/dt + β·∇u = 0. The weak form is M du/dt = K u, with
// inflow boundary value 0. K is the volume term -∫(β·∇u) v plus the upwind
// numerical flux on interior faces and on inflow boundary faces.
// ForwardEuler integrates that ODE with forward Euler. Each step solves the
// mass system with CG. The advection matrix is not symmetric and is not solved.
package l2
