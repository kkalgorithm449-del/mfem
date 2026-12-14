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

package algorithms

import (
	"math"
	"path/filepath"
	"runtime"
	"testing"

	"mfem.org/goport/fem/discretize"
	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

func TestDiffusionPACenterQuad(t *testing.T) {
	m, err := mesh.ReadMeshFile(testdataFile("center-quad.mesh"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NE() != 4 || m.NV() != 5 {
		t.Fatalf("center-quad has %d elements and %d vertices", m.NE(), m.NV())
	}
	pa, err := NewDiffusionPA(m)
	if err != nil {
		t.Fatal(err)
	}
	if pa.Size() != 5 {
		t.Fatalf("operator size %d, want 5", pa.Size())
	}
	A := assembledDiffusion(t, m)
	if A.Height() != 5 || A.Width() != 5 {
		t.Fatalf("assembled matrix is %d x %d", A.Height(), A.Width())
	}

	ones := []float64{1, 1, 1, 1, 1}
	y := applyPA(t, pa, ones)
	ax := sparseMult(A, ones)
	for i := range ones {
		if math.Abs(y[i]) >= 1e-8 {
			t.Fatalf("partial assembly of ones[%d] = %g", i, y[i])
		}
		if math.Abs(ax[i]) >= 1e-8 {
			t.Fatalf("assembled diffusion of ones[%d] = %g", i, ax[i])
		}
	}
	assertCloseAction(t, y, ax)

	spike := []float64{0, 0, 0, 0, 1}
	y = applyPA(t, pa, spike)
	ax = sparseMult(A, spike)
	assertCloseAction(t, y, ax)

	if _, err := pa.Apply([]float64{1, 2, 3}); err == nil {
		t.Fatal("short vector was accepted")
	}
}

func TestDiffusionPARejectsNonTriangle(t *testing.T) {
	sq := &mesh.Mesh{
		Dim:       2,
		Vertices:  [][3]float64{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
		ElemGeom:  []mesh.Geom{mesh.Square},
		ElemVerts: [][]int{{0, 1, 2, 3}},
	}
	if _, err := NewDiffusionPA(sq); err == nil {
		t.Fatal("square mesh was accepted")
	}
	if _, err := NewDiffusionPA(nil); err == nil {
		t.Fatal("nil mesh was accepted")
	}
}

func assembledDiffusion(t *testing.T, m *mesh.Mesh) *linalg.SparseMatrix {
	t.Helper()
	s, err := discretize.NewH1Space(m, 1)
	if err != nil {
		t.Fatal(err)
	}
	bf := discretize.NewBilinearForm(s)
	bf.AddDiffusion(discretize.ConstantCoefficient{Value: 1})
	if err := bf.Assemble(); err != nil {
		t.Fatal(err)
	}
	return bf.Matrix()
}

func applyPA(t *testing.T, pa *DiffusionPA, x []float64) []float64 {
	t.Helper()
	y, err := pa.Apply(x)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

func sparseMult(A *linalg.SparseMatrix, x []float64) []float64 {
	xv := linalg.NewVector(len(x))
	copy(xv.Data, x)
	yv := linalg.NewVector(len(x))
	A.Mult(xv, yv)
	out := make([]float64, len(x))
	copy(out, yv.Data)
	return out
}

func assertCloseAction(t *testing.T, y, ax []float64) {
	t.Helper()
	if len(y) != len(ax) {
		t.Fatalf("lengths %d and %d", len(y), len(ax))
	}
	diff := 0.0
	for i := range y {
		d := math.Abs(y[i] - ax[i])
		if d > diff {
			diff = d
		}
	}
	t.Logf("max |A_pa x - A x| = %g", diff)
	if diff >= 1e-8 {
		t.Fatalf("max |A_pa x - A x| = %g\nA_pa x = %v\nA x = %v", diff, y, ax)
	}
}

func testdataFile(name string) string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", name)
}
