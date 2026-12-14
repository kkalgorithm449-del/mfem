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

import "strconv"

// Counts match fem/geom.hpp Geometry::NumVerts, NumEdges, and NumFaces.
// Index order is point, segment, triangle, square, tetrahedron, cube, wedge, pyramid.
var (
	numVerts = [8]int{1, 2, 3, 4, 4, 8, 6, 5}
	numEdges = [8]int{0, 1, 3, 4, 6, 12, 9, 8}
	numFaces = [8]int{0, 0, 1, 1, 4, 6, 5, 5}
)

// Local connectivity matches fem/geom.hpp Geometry::Constants.
var (
	triEdges  = [3][2]int{{0, 1}, {1, 2}, {2, 0}}
	quadEdges = [4][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 0}}
	tetEdges  = [6][2]int{{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}
	tetFaces  = [4][3]int{{1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1}}
	cubeEdges = [12][2]int{
		{0, 1}, {1, 2}, {3, 2}, {0, 3}, {4, 5}, {5, 6},
		{7, 6}, {4, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
	}
	cubeFaces = [6][4]int{
		{3, 2, 1, 0}, {0, 1, 5, 4}, {1, 2, 6, 5},
		{2, 3, 7, 6}, {3, 0, 4, 7}, {4, 5, 6, 7},
	}
)

// NumVerts returns the number of vertices of g, or 0 when g is unknown.
// The eight geometry types use fem/geom.hpp NumVerts: 1, 2, 3, 4, 4, 8, 6, 5.
func NumVerts(g Geom) int {
	if g < Point || g > Pyramid {
		return 0
	}
	return numVerts[g]
}

// NumEdges returns the number of edges of g, or 0 when g is unknown.
// fem/geom.hpp NumEdges is 0, 1, 3, 4, 6, 12, 9, 8.
func NumEdges(g Geom) int {
	if g < Point || g > Pyramid {
		return 0
	}
	return numEdges[g]
}

// NumFaces returns the number of faces of g, or 0 when g is unknown.
// fem/geom.hpp NumFaces is 0, 0, 1, 1, 4, 6, 5, 5.
func NumFaces(g Geom) int {
	if g < Point || g > Pyramid {
		return 0
	}
	return numFaces[g]
}

// String returns the geometry name used in refinement errors.
func (g Geom) String() string {
	switch g {
	case Point:
		return "point"
	case Segment:
		return "segment"
	case Triangle:
		return "triangle"
	case Square:
		return "square"
	case Tetrahedron:
		return "tetrahedron"
	case Cube:
		return "cube"
	case Wedge:
		return "wedge"
	case Pyramid:
		return "pyramid"
	default:
		return "geometry " + strconv.Itoa(int(g))
	}
}

func geomDim(g Geom) int {
	switch g {
	case Point:
		return 0
	case Segment:
		return 1
	case Triangle, Square:
		return 2
	case Tetrahedron, Cube, Wedge, Pyramid:
		return 3
	default:
		return -1
	}
}

// facetsOf returns codimension-1 facets as local vertex ids.
// In 2D those facets are edges. A false ok means g is not a known geometry.
func facetsOf(g Geom) ([][]int, bool) {
	switch g {
	case Point:
		return [][]int{}, true
	case Segment:
		return [][]int{{0}, {1}}, true
	case Triangle:
		return rows2(triEdges[:]), true
	case Square:
		return rows2(quadEdges[:]), true
	case Tetrahedron:
		return rows3(tetFaces[:]), true
	case Cube:
		return rows4(cubeFaces[:]), true
	case Wedge:
		return [][]int{
			{0, 2, 1}, {3, 4, 5}, {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5},
		}, true
	case Pyramid:
		return [][]int{
			{3, 2, 1, 0}, {0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4},
		}, true
	default:
		return nil, false
	}
}

func rows2(src [][2]int) [][]int {
	out := make([][]int, len(src))
	for i := range src {
		out[i] = []int{src[i][0], src[i][1]}
	}
	return out
}

func rows3(src [][3]int) [][]int {
	out := make([][]int, len(src))
	for i := range src {
		out[i] = []int{src[i][0], src[i][1], src[i][2]}
	}
	return out
}

func rows4(src [][4]int) [][]int {
	out := make([][]int, len(src))
	for i := range src {
		out[i] = []int{src[i][0], src[i][1], src[i][2], src[i][3]}
	}
	return out
}
