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

package linalg

// Unimplemented lists the C++ sources for libraries this package does not
// port: hypre, PETSc, SLEPc, SUNDIALS, SuperLU, MUMPS, STRUMPACK, Ginkgo,
// AmgX, MKL Pardiso, and SuiteSparse. None of their numerical results are
// reproduced here.
//
// SuiteSparse has no translation unit of its own. UMFPackSolver and KLUSolver
// live in solvers.cpp and solvers.hpp, and ComplexUMFPackSolver lives in
// complex_operator.cpp and complex_operator.hpp. solvers.cpp also contains
// the Krylov methods this package does implement (CG, MINRES, GMRES); only
// the SuiteSparse solvers in that file are left out.
var Unimplemented = []string{
	"amgxsolver.cpp",
	"amgxsolver.hpp",
	"complex_operator.cpp",
	"complex_operator.hpp",
	"cpardiso.cpp",
	"cpardiso.hpp",
	"ginkgo.cpp",
	"ginkgo.hpp",
	"hypre.cpp",
	"hypre.hpp",
	"hypre_parcsr.cpp",
	"hypre_parcsr.hpp",
	"mumps.cpp",
	"mumps.hpp",
	"pardiso.cpp",
	"pardiso.hpp",
	"petsc.cpp",
	"petsc.hpp",
	"petscinternals.hpp",
	"slepc.cpp",
	"slepc.hpp",
	"solvers.cpp",
	"solvers.hpp",
	"strumpack.cpp",
	"strumpack.hpp",
	"sundials.cpp",
	"sundials.hpp",
	"superlu.cpp",
	"superlu.hpp",
}
