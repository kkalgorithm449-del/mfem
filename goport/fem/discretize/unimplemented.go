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
// goport/fem/algorithms. Discontinuous L2 spaces live in goport/fem/l2.
// Lowest-order H(div) and H(curl) triangles live in goport/fem/mixed.
// Order-1 boundary loads are AssembleBoundaryLoad in this package.
// Nothing here panics with "not implemented"; callers get an error from
// constructors that reject an unsupported order or geometry.
const (
	UnimplementedPartialAssembly        = "partial assembly"
	UnimplementedTMOP                   = "TMOP"
	UnimplementedNonlinearForms         = "nonlinear forms"
	UnimplementedStaticCondensation     = "static condensation"
	UnimplementedDGFace                 = "DG face terms"
	UnimplementedNURBS                  = "NURBS elements"
	UnimplementedPyramid                = "pyramids"
	UnimplementedPrism                  = "prisms"
	UnimplementedPoint                  = "point elements"
	UnimplementedSegmentOrderAbove2     = "segment orders above 2"
	UnimplementedTriangleOrderAbove3    = "triangle orders above 3"
	UnimplementedSquareOrderAbove2      = "square orders above 2"
	UnimplementedTetrahedronOrderAbove2 = "tetrahedron orders above 2"
	UnimplementedCubeOrderAbove2        = "cube orders above 2"
	UnimplementedHighOrderGeometry      = "curved mesh nodes of order greater than 1"
	UnimplementedBoundaryBilinear       = "boundary bilinear integrators"
	UnimplementedVectorCoefficients     = "vector and matrix coefficients"
	UnimplementedTimeCoefficients       = "time-dependent coefficients"
	UnimplementedTriangleOrderAbove6    = "triangle quadrature above order 6"
	UnimplementedTetQuadratureAbove2    = "tetrahedron quadrature above order 2"
	UnimplementedGaussLegendreAbove4    = "Gauss-Legendre rules with more than 4 points"
)
