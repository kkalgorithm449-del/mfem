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

// Package algorithms ports a tested subset of MFEM's fem algorithms past
// order-1 Poisson assembly.
//
// Implemented here:
//
//   - Schur complement static condensation (the elimination in fem/staticcond.cpp)
//   - one scalar Newton update, the 1D case of the Newton loop that drives a NonlinearForm
//   - centroid-rule elementwise L2 error of an order-1 GridFunction
//   - order-1 H1 prolongation onto one uniform triangle refinement
//   - TMOP metric 001 (fem/tmop/metrics/001.cpp)
//   - matrix-free order-1 triangle diffusion, checked against the element matrix
//   - partial assembly of that diffusion operator on a whole triangle mesh
//
// C++ files that are not executed are string constants in unimplemented.go.
// Those solvers are absent. They do not return a zero vector or a success flag.
package algorithms

// Ready is true once the subset documented above is implemented.
// Unimplemented names the C++ sources this package does not run.
var Ready = true
