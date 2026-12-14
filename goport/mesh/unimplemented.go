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

package mesh

// C++ sources that this package does not implement. They are not stubbed
// as successful no-ops. UnimplementedNURBS is the remainder of nurbs.cpp
// after MFEM NURBS mesh v1.0 reading: knot insertion, refinement, and
// NURBS finite-element spaces.
const (
	UnimplementedNCMesh = "ncmesh.cpp"
	UnimplementedNURBS  = "nurbs refinement"
	UnimplementedPMesh  = "pmesh.cpp"
	UnimplementedPUMI   = "pumi.cpp"
)
