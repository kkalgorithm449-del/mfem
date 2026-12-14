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

import (
	"bytes"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// GLVisWriter formats the text protocol that ex1 sends on a socketstream:
//
//	solution
//	<mesh>
//	FiniteElementSpace
//	FiniteElementCollection: <name>
//	VDim: <vdim>
//	Ordering: <ordering>
//
//	<one value per line>
//
// Bytes are appended to an internal buffer. The writer does not open a socket.
type GLVisWriter struct {
	buf bytes.Buffer
	// Prec is the number of significant digits for solution values.
	// Zero means 8, which is the precision ex1 sets on the socket stream.
	Prec int
}

// NewGLVisWriter returns a writer with precision 8.
func NewGLVisWriter() *GLVisWriter {
	return &GLVisWriter{Prec: 8}
}

// Reset clears the buffer.
func (w *GLVisWriter) Reset() {
	if w == nil {
		return
	}
	w.buf.Reset()
}

// String returns the buffered protocol text.
func (w *GLVisWriter) String() string {
	if w == nil {
		return ""
	}
	return w.buf.String()
}

// Bytes returns a copy of the buffered protocol text.
func (w *GLVisWriter) Bytes() []byte {
	if w == nil {
		return nil
	}
	return append([]byte(nil), w.buf.Bytes()...)
}

// Solution appends one GLVis "solution" record. mesh is the mesh text
// (MFEM mesh v1.0). collection is the finite element collection name,
// for example "H1_2D_P1". ordering is 0 for byNODES and 1 for byVDIM.
// values are written one per line, which is Vector::Print with width 1.
func (w *GLVisWriter) Solution(mesh, collection string, vdim, ordering int, values []float64) error {
	if w == nil {
		return Errorf("nil GLVisWriter")
	}
	prec := w.Prec
	if prec <= 0 {
		prec = 8
	}
	if _, err := io.WriteString(&w.buf, "solution\n"); err != nil {
		return err
	}
	if mesh != "" {
		if _, err := io.WriteString(&w.buf, mesh); err != nil {
			return err
		}
		if !strings.HasSuffix(mesh, "\n") {
			if _, err := io.WriteString(&w.buf, "\n"); err != nil {
				return err
			}
		}
	}
	if _, err := fmt.Fprintf(&w.buf,
		"FiniteElementSpace\nFiniteElementCollection: %s\nVDim: %d\nOrdering: %d\n\n",
		collection, vdim, ordering); err != nil {
		return err
	}
	for _, v := range values {
		if _, err := io.WriteString(&w.buf, strconv.FormatFloat(v, 'g', prec, 64)); err != nil {
			return err
		}
		if _, err := io.WriteString(&w.buf, "\n"); err != nil {
			return err
		}
	}
	return nil
}

// Keys appends a GLVis keys command, "keys <keys>\n".
func (w *GLVisWriter) Keys(keys string) error {
	if w == nil {
		return Errorf("nil GLVisWriter")
	}
	_, err := fmt.Fprintf(&w.buf, "keys %s\n", keys)
	return err
}
