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

// Generalized Hilbert curves for rectangular element grids.
// Port of NCMesh::HilbertSfc2D, HilbertSfc3D, GridSfcOrdering2D, and
// GridSfcOrdering3D in mesh/ncmesh.cpp. Even widths are the case the curve
// is written for; odd widths can take one diagonal step.

func sgn(x int) int {
	if x < 0 {
		return -1
	}
	if x > 0 {
		return 1
	}
	return 0
}

func iabs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// hilbertSfc2D appends the curve for the rectangle based at (x, y) with major
// step (ax, ay) and orthogonal step (bx, by). Coordinates are interleaved.
func hilbertSfc2D(x, y, ax, ay, bx, by int, coords *[]int) {
	w := iabs(ax + ay)
	h := iabs(bx + by)

	dax, day := sgn(ax), sgn(ay) // unit major direction ("right")
	dbx, dby := sgn(bx), sgn(by) // unit orthogonal direction ("up")

	if h == 1 { // trivial row fill
		for i := 0; i < w; i++ {
			*coords = append(*coords, x, y)
			x += dax
			y += day
		}
		return
	}
	if w == 1 { // trivial column fill
		for i := 0; i < h; i++ {
			*coords = append(*coords, x, y)
			x += dbx
			y += dby
		}
		return
	}

	ax2, ay2 := ax/2, ay/2
	bx2, by2 := bx/2, by/2

	w2 := iabs(ax2 + ay2)
	h2 := iabs(bx2 + by2)

	if 2*w > 3*h { // long case: split in two parts only
		if (w2&0x1) != 0 && w > 2 {
			ax2 += dax
			ay2 += day // prefer even steps
		}
		hilbertSfc2D(x, y, ax2, ay2, bx, by, coords)
		hilbertSfc2D(x+ax2, y+ay2, ax-ax2, ay-ay2, bx, by, coords)
		return
	}

	// standard case: one step up, one long horizontal step, one step down
	if (h2&0x1) != 0 && h > 2 {
		bx2 += dbx
		by2 += dby // prefer even steps
	}
	hilbertSfc2D(x, y, bx2, by2, ax2, ay2, coords)
	hilbertSfc2D(x+bx2, y+by2, ax, ay, bx-bx2, by-by2, coords)
	hilbertSfc2D(x+(ax-dax)+(bx2-dbx), y+(ay-day)+(by2-dby),
		-bx2, -by2, -(ax - ax2), -(ay - ay2), coords)
}

// hilbertSfc3D appends the curve for the box based at (x, y, z) with steps
// (ax, ay, az), (bx, by, bz), and (cx, cy, cz). Coordinates are interleaved.
func hilbertSfc3D(x, y, z, ax, ay, az, bx, by, bz, cx, cy, cz int, coords *[]int) {
	w := iabs(ax + ay + az)
	h := iabs(bx + by + bz)
	d := iabs(cx + cy + cz)

	dax, day, daz := sgn(ax), sgn(ay), sgn(az) // unit major dir ("right")
	dbx, dby, dbz := sgn(bx), sgn(by), sgn(bz) // unit ortho dir ("forward")
	dcx, dcy, dcz := sgn(cx), sgn(cy), sgn(cz) // unit ortho dir ("up")

	// trivial row/column fills
	if h == 1 && d == 1 {
		for i := 0; i < w; i++ {
			*coords = append(*coords, x, y, z)
			x += dax
			y += day
			z += daz
		}
		return
	}
	if w == 1 && d == 1 {
		for i := 0; i < h; i++ {
			*coords = append(*coords, x, y, z)
			x += dbx
			y += dby
			z += dbz
		}
		return
	}
	if w == 1 && h == 1 {
		for i := 0; i < d; i++ {
			*coords = append(*coords, x, y, z)
			x += dcx
			y += dcy
			z += dcz
		}
		return
	}

	ax2, ay2, az2 := ax/2, ay/2, az/2
	bx2, by2, bz2 := bx/2, by/2, bz/2
	cx2, cy2, cz2 := cx/2, cy/2, cz/2

	w2 := iabs(ax2 + ay2 + az2)
	h2 := iabs(bx2 + by2 + bz2)
	d2 := iabs(cx2 + cy2 + cz2)

	// prefer even steps
	if (w2&0x1) != 0 && w > 2 {
		ax2 += dax
		ay2 += day
		az2 += daz
	}
	if (h2&0x1) != 0 && h > 2 {
		bx2 += dbx
		by2 += dby
		bz2 += dbz
	}
	if (d2&0x1) != 0 && d > 2 {
		cx2 += dcx
		cy2 += dcy
		cz2 += dcz
	}

	// wide case, split in w only
	if (2*w > 3*h) && (2*w > 3*d) {
		hilbertSfc3D(x, y, z,
			ax2, ay2, az2,
			bx, by, bz,
			cx, cy, cz, coords)
		hilbertSfc3D(x+ax2, y+ay2, z+az2,
			ax-ax2, ay-ay2, az-az2,
			bx, by, bz,
			cx, cy, cz, coords)
		return
	}
	// do not split in d
	if 3*h > 4*d {
		hilbertSfc3D(x, y, z,
			bx2, by2, bz2,
			cx, cy, cz,
			ax2, ay2, az2, coords)
		hilbertSfc3D(x+bx2, y+by2, z+bz2,
			ax, ay, az,
			bx-bx2, by-by2, bz-bz2,
			cx, cy, cz, coords)
		hilbertSfc3D(x+(ax-dax)+(bx2-dbx),
			y+(ay-day)+(by2-dby),
			z+(az-daz)+(bz2-dbz),
			-bx2, -by2, -bz2,
			cx, cy, cz,
			-(ax - ax2), -(ay - ay2), -(az - az2), coords)
		return
	}
	// do not split in h
	if 3*d > 4*h {
		hilbertSfc3D(x, y, z,
			cx2, cy2, cz2,
			ax2, ay2, az2,
			bx, by, bz, coords)
		hilbertSfc3D(x+cx2, y+cy2, z+cz2,
			ax, ay, az,
			bx, by, bz,
			cx-cx2, cy-cy2, cz-cz2, coords)
		hilbertSfc3D(x+(ax-dax)+(cx2-dcx),
			y+(ay-day)+(cy2-dcy),
			z+(az-daz)+(cz2-dcz),
			-cx2, -cy2, -cz2,
			-(ax - ax2), -(ay - ay2), -(az - az2),
			bx, by, bz, coords)
		return
	}

	// regular case, split in all w/h/d
	hilbertSfc3D(x, y, z,
		bx2, by2, bz2,
		cx2, cy2, cz2,
		ax2, ay2, az2, coords)
	hilbertSfc3D(x+bx2, y+by2, z+bz2,
		cx, cy, cz,
		ax2, ay2, az2,
		bx-bx2, by-by2, bz-bz2, coords)
	hilbertSfc3D(x+(bx2-dbx)+(cx-dcx),
		y+(by2-dby)+(cy-dcy),
		z+(bz2-dbz)+(cz-dcz),
		ax, ay, az,
		-bx2, -by2, -bz2,
		-(cx - cx2), -(cy - cy2), -(cz - cz2), coords)
	hilbertSfc3D(x+(ax-dax)+bx2+(cx-dcx),
		y+(ay-day)+by2+(cy-dcy),
		z+(az-daz)+bz2+(cz-dcz),
		-cx, -cy, -cz,
		-(ax - ax2), -(ay - ay2), -(az - az2),
		bx-bx2, by-by2, bz-bz2, coords)
	hilbertSfc3D(x+(ax-dax)+(bx2-dbx),
		y+(ay-day)+(by2-dby),
		z+(az-daz)+(bz2-dbz),
		-bx2, -by2, -bz2,
		cx2, cy2, cz2,
		-(ax - ax2), -(ay - ay2), -(az - az2), coords)
}

// gridSfcOrdering2D returns interleaved (i, j) element corners for a
// width-by-height grid. The major axis is the longer side.
func gridSfcOrdering2D(width, height int) []int {
	coords := make([]int, 0, 2*width*height)
	if width >= height {
		hilbertSfc2D(0, 0, width, 0, 0, height, &coords)
	} else {
		hilbertSfc2D(0, 0, 0, height, width, 0, &coords)
	}
	return coords
}

// gridSfcOrdering3D returns interleaved (i, j, k) element corners for a
// width-by-height-by-depth grid. The major axis is the longest side.
func gridSfcOrdering3D(width, height, depth int) []int {
	coords := make([]int, 0, 3*width*height*depth)
	if width >= height && width >= depth {
		hilbertSfc3D(0, 0, 0,
			width, 0, 0,
			0, height, 0,
			0, 0, depth, &coords)
	} else if height >= width && height >= depth {
		hilbertSfc3D(0, 0, 0,
			0, height, 0,
			width, 0, 0,
			0, 0, depth, &coords)
	} else { // depth >= width && depth >= height
		hilbertSfc3D(0, 0, 0,
			0, 0, depth,
			width, 0, 0,
			0, height, 0, &coords)
	}
	return coords
}
