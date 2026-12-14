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

package discretize

// Features this package deliberately does not implement. Partial assembly,
// TMOP, nonlinear forms, static condensation, and DG face terms belong to
// goport/fem/algorithms. Nothing here panics with "not implemented"; callers
// get an error from constructors that reject an unsupported order or geometry.
const (
	UnimplementedPartialAssembly     = "partial assembly"
	UnimplementedTMOP                = "TMOP"
	UnimplementedNonlinearForms      = "nonlinear forms"
	UnimplementedStaticCondensation  = "static condensation"
	UnimplementedDGFace              = "DG face terms"
	UnimplementedL2                  = "L2 elements"
	UnimplementedHDiv                = "H(div) elements"
	UnimplementedHCurl               = "H(curl) elements"
	UnimplementedNURBS               = "NURBS elements"
	UnimplementedPyramid             = "pyramids"
	UnimplementedPrism               = "prisms"
	UnimplementedPoint               = "point elements"
	UnimplementedH1OrderAbove2       = "H1 orders above 2"
	UnimplementedSegmentOrder2       = "order-2 segments"
	UnimplementedTetOrder2           = "order-2 tetrahedra"
	UnimplementedCubeOrder2          = "order-2 cubes"
	UnimplementedHighOrderGeometry   = "curved mesh nodes of order greater than 1"
	UnimplementedBoundaryIntegrators = "boundary linear and bilinear integrators"
	UnimplementedVectorCoefficients  = "vector and matrix coefficients"
	UnimplementedTimeCoefficients    = "time-dependent coefficients"
	UnimplementedTriangleOrderAbove4 = "triangle quadrature above order 4"
	UnimplementedTetQuadratureAbove2 = "tetrahedron quadrature above order 2"
	UnimplementedGaussLegendreAbove4 = "Gauss-Legendre rules with more than 4 points"
)
