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

import (
	"errors"
	"fmt"
	"io"
	"strconv"
)

func (m *Mesh) coordinateDim() int {
	if m.spaceDim >= 1 && m.spaceDim <= 3 {
		return m.spaceDim
	}
	d := m.Dim
	if d < 1 {
		d = 1
	}
	if d > 3 {
		d = 3
	}
	for i := range m.Vertices {
		v := &m.Vertices[i]
		if d < 2 && v[1] != 0 {
			d = 2
		}
		if d < 3 && v[2] != 0 {
			d = 3
		}
	}
	return d
}

func checkWrittenElement(g Geom, verts []int, nv int) error {
	n, ok := vertexCount(g)
	if !ok {
		return fmt.Errorf("unsupported geometry %d", int(g))
	}
	if len(verts) != n {
		return fmt.Errorf("geometry %d has %d vertices, want %d", int(g), len(verts), n)
	}
	for _, id := range verts {
		if id < 0 || id >= nv {
			return fmt.Errorf("vertex %d out of range", id)
		}
	}
	return nil
}

func writeElement(w io.Writer, attr int, g Geom, verts []int) error {
	if _, err := fmt.Fprintf(w, "%d %d", attr, int(g)); err != nil {
		return err
	}
	for _, id := range verts {
		if _, err := fmt.Fprintf(w, " %d", id); err != nil {
			return err
		}
	}
	_, err := io.WriteString(w, "\n")
	return err
}

// Write emits mesh v1.0 with dimension, elements, boundary, and vertices.
// Coordinates use strconv.FormatFloat with format 'g' and precision 16.
func (m *Mesh) Write(w io.Writer) error {
	if m == nil {
		return errors.New("mesh: nil mesh")
	}
	if m.nurbs {
		return errors.New("mesh: writing NURBS meshes is not supported")
	}
	if w == nil {
		return errors.New("mesh: nil writer")
	}
	if len(m.ElemGeom) != len(m.ElemVerts) || len(m.ElemAttr) != len(m.ElemVerts) {
		return errors.New("mesh: element arrays have different lengths")
	}
	if len(m.BdrGeom) != len(m.BdrVerts) || len(m.BdrAttr) != len(m.BdrVerts) {
		return errors.New("mesh: boundary arrays have different lengths")
	}
	nv := len(m.Vertices)
	for i := range m.ElemVerts {
		if err := checkWrittenElement(m.ElemGeom[i], m.ElemVerts[i], nv); err != nil {
			return fmt.Errorf("mesh: element %d: %w", i, err)
		}
	}
	for i := range m.BdrVerts {
		if err := checkWrittenElement(m.BdrGeom[i], m.BdrVerts[i], nv); err != nil {
			return fmt.Errorf("mesh: boundary element %d: %w", i, err)
		}
	}

	if _, err := fmt.Fprintf(w, "MFEM mesh v1.0\n\ndimension\n%d\n\nelements\n%d\n", m.Dim, len(m.ElemVerts)); err != nil {
		return err
	}
	for i := range m.ElemVerts {
		if err := writeElement(w, m.ElemAttr[i], m.ElemGeom[i], m.ElemVerts[i]); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintf(w, "\nboundary\n%d\n", len(m.BdrVerts)); err != nil {
		return err
	}
	for i := range m.BdrVerts {
		if err := writeElement(w, m.BdrAttr[i], m.BdrGeom[i], m.BdrVerts[i]); err != nil {
			return err
		}
	}
	sd := m.coordinateDim()
	if _, err := fmt.Fprintf(w, "\nvertices\n%d\n%d\n", nv, sd); err != nil {
		return err
	}
	for i := range m.Vertices {
		v := &m.Vertices[i]
		for c := 0; c < sd; c++ {
			if c > 0 {
				if _, err := io.WriteString(w, " "); err != nil {
					return err
				}
			}
			if _, err := io.WriteString(w, strconv.FormatFloat(v[c], 'g', 16, 64)); err != nil {
				return err
			}
		}
		if _, err := io.WriteString(w, "\n"); err != nil {
			return err
		}
	}
	return nil
}
