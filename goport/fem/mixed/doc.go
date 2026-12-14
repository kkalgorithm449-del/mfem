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

// Package mixed implements the lowest-order H(div) and H(curl) triangle
// elements: Raviart-Thomas RT0 and the Nedelec edge element of order 1.
// Each has one degree of freedom per edge. The package is pure Go and does
// not use cgo.
//
// Reference-edge orientation, which way is positive:
//
// The reference triangle has vertices (0,0), (1,0), and (0,1). Its edges
// follow fem/geom.hpp Geometry::Constants for a triangle. Positive direction
// runs from the first local vertex to the second:
//
//	edge 0: (0,0) -> (1,0), positive tangent (1, 0)
//	edge 1: (1,0) -> (0,1), positive tangent (-1, 1)
//	edge 2: (0,1) -> (0,0), positive tangent (0, -1)
//
// Those tangents are the edge displacement vectors, not unit vectors. The
// RT0 outward normals are the same vectors turned 90 degrees clockwise, so
// each normal points out of the reference triangle and has the same length
// as its edge: (0,-1), (1,1), (-1,0). A degree of freedom is the integral
// of the normal or tangential component along the edge. On these elements
// that component is constant, so the integral equals the pointwise dot
// product with the tangent or normal above.
package mixed
