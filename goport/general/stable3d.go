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

package general

// stable3d.go ports two pieces used for tetrahedra.
//
// STable3D is the symmetric triplet table in general/stable3d.hpp. Mesh code
// uses it to number a face once for every permutation of its three vertices.
//
// Stable3D is the orientation predicate Mesh::CheckElementOrientation applies
// to a tetrahedron: the determinant of the three edge vectors from the first
// vertex. A positive value matches the reference order
// (0,0,0), (1,0,0), (0,1,0), (0,0,1). A negative value is the opposite order.
// The C++ check aborts only through mfem_error; this function returns the
// determinant and does not abort.

type s3node struct {
	prev   int
	column int
	floor  int
	number int
}

// STable3D stores one node for each unordered triplet of distinct indices.
type STable3D struct {
	rows  []int
	nodes []s3node
}

// NewSTable3D returns a table with nr rows. The smallest index of a triplet
// selects the row, so nr must exceed every index that will be used as a row.
func NewSTable3D(nr int) *STable3D {
	if nr < 0 {
		nr = 0
	}
	rows := make([]int, nr)
	for i := range rows {
		rows[i] = -1
	}
	return &STable3D{rows: rows}
}

// NumberOfElements returns how many distinct triplets have been inserted.
func (t *STable3D) NumberOfElements() int {
	if t == nil {
		return 0
	}
	return len(t.nodes)
}

// Push returns the number assigned to the unordered triplet (r, c, f).
// The first insertion of a triplet gets the next integer starting at 0.
// Later calls with any permutation return that same number.
// The three indices must be distinct and the smallest must be a valid row.
// Otherwise Push returns -1.
func (t *STable3D) Push(r, c, f int) int {
	if t == nil || r == c || c == f || f == r {
		return -1
	}
	r, c, f = sort3(r, c, f)
	if r < 0 || r >= len(t.rows) {
		return -1
	}
	for id := t.rows[r]; id >= 0; id = t.nodes[id].prev {
		n := &t.nodes[id]
		if n.column == c && n.floor == f {
			return n.number
		}
	}
	id := len(t.nodes)
	t.nodes = append(t.nodes, s3node{
		prev:   t.rows[r],
		column: c,
		floor:  f,
		number: id,
	})
	t.rows[r] = id
	return id
}

// Index returns the number assigned to (r, c, f), or -1 when it is absent.
func (t *STable3D) Index(r, c, f int) int {
	if t == nil || r == c || c == f || f == r {
		return -1
	}
	r, c, f = sort3(r, c, f)
	if r < 0 || r >= len(t.rows) {
		return -1
	}
	for id := t.rows[r]; id >= 0; id = t.nodes[id].prev {
		n := &t.nodes[id]
		if n.column == c && n.floor == f {
			return n.number
		}
	}
	return -1
}

// Get returns the number assigned to (r, c, f). A missing triplet returns an
// error. The C++ call operator aborts in that case.
func (t *STable3D) Get(r, c, f int) (int, error) {
	id := t.Index(r, c, f)
	if id < 0 {
		return 0, Errorf("STable3D: (%d,%d,%d) not in table", r, c, f)
	}
	return id, nil
}

// Push4 inserts the triplet of the three smallest values among (r, c, f, fourth).
// All four values must be distinct. Otherwise Push4 returns -1.
func (t *STable3D) Push4(r, c, f, fourth int) int {
	if t == nil || !distinct4(r, c, f, fourth) {
		return -1
	}
	i := 0
	max := r
	if max < c {
		max = c
		i = 1
	}
	if max < f {
		max = f
		i = 2
	}
	if max < fourth {
		i = 3
	}
	switch i {
	case 0:
		return t.Push(c, f, fourth)
	case 1:
		return t.Push(r, f, fourth)
	case 2:
		return t.Push(r, c, fourth)
	default:
		return t.Push(r, c, f)
	}
}

// Index4 returns the number assigned to the three smallest values among
// (r, c, f, fourth), or -1 when that triplet is absent.
func (t *STable3D) Index4(r, c, f, fourth int) int {
	if t == nil || !distinct4(r, c, f, fourth) {
		return -1
	}
	i := 0
	max := r
	if max < c {
		max = c
		i = 1
	}
	if max < f {
		max = f
		i = 2
	}
	if max < fourth {
		i = 3
	}
	switch i {
	case 0:
		return t.Index(c, f, fourth)
	case 1:
		return t.Index(r, f, fourth)
	case 2:
		return t.Index(r, c, fourth)
	default:
		return t.Index(r, c, f)
	}
}

func distinct4(a, b, c, d int) bool {
	return a != b && a != c && a != d && b != c && b != d && c != d
}

// sort3 matches Sort3 in stable3d.cpp. The result is nondecreasing.
func sort3(r, c, f int) (int, int, int) {
	if r > c {
		if c > f {
			r, f = f, r
		} else if r > f {
			r, c, f = c, f, r
		} else {
			r, c = c, r
		}
	} else if c > f {
		if r > f {
			r, c, f = f, r, c
		} else {
			c, f = f, c
		}
	}
	return r, c, f
}

// Stable3D is the tetrahedron orientation predicate. It returns
// det(b-a, c-a, d-a), which is six times the signed volume.
// Mesh::CheckElementOrientation builds the same matrix, with columns
// (or rows; the determinant agrees) equal to those edge vectors, and treats
// a negative value as the wrong orientation.
func Stable3D(a, b, c, d [3]float64) float64 {
	ax := b[0] - a[0]
	ay := b[1] - a[1]
	az := b[2] - a[2]
	bx := c[0] - a[0]
	by := c[1] - a[1]
	bz := c[2] - a[2]
	cx := d[0] - a[0]
	cy := d[1] - a[1]
	cz := d[2] - a[2]
	return ax*(by*cz-bz*cy) - ay*(bx*cz-bz*cx) + az*(bx*cy-by*cx)
}
