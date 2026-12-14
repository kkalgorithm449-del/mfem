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

// Command ex1 solves the Poisson problem from MFEM example 1 on order-1 H1
// triangles and quadrilaterals.
package main

import (
	"flag"
	"fmt"
	"io"
	"math"
	"os"

	"mfem.org/goport/fem"
	"mfem.org/goport/linalg"
	"mfem.org/goport/mesh"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

// refinementLevels is floor(log(50000/NE) / log(2) / dim), the same count as
// MFEM example 1. The result is how many uniform refinements keep NE <= 50000.
func refinementLevels(ne, dim int) int {
	if ne <= 0 || dim <= 0 {
		return 0
	}
	levels := math.Floor(math.Log(50000.0/float64(ne)) / math.Log(2) / float64(dim))
	if levels < 0 || math.IsNaN(levels) || math.IsInf(levels, 0) {
		return 0
	}
	return int(levels)
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("ex1", flag.ContinueOnError)
	fs.SetOutput(stderr)
	meshFile := fs.String("m", "", "Mesh file to use")
	order := fs.Int("o", 1, "Finite element order (only 1 is supported)")
	vis := fs.Bool("vis", false, "Enable visualization; a socket is not opened")
	noVis := fs.Bool("no-vis", false, "Disable visualization")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	// -vis and -no-vis match MFEM example 1. Visualization does not open a socket.
	_, _ = vis, noVis

	if *order != 1 {
		fmt.Fprintf(stderr, "goport/cmd/ex1: order %d is not supported\n", *order)
		return 1
	}
	if *meshFile == "" {
		fmt.Fprintln(stderr, "goport/cmd/ex1: -m mesh file is required")
		return 1
	}
	if !fem.Ready {
		fmt.Fprintln(stderr, "goport/cmd/ex1: fem package is still a contract stub")
		return 1
	}

	m, err := mesh.ReadMeshFile(*meshFile)
	if err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex1: %v\n", err)
		return 1
	}
	dim := m.Dimension()
	levels := refinementLevels(m.NE(), dim)
	for l := 0; l < levels; l++ {
		if err := m.UniformRefinement(); err != nil {
			fmt.Fprintf(stderr, "goport/cmd/ex1: %v\n", err)
			return 1
		}
	}

	fespace, err := fem.NewH1Space(m, *order)
	if err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex1: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "Number of finite element unknowns: %d\n", fespace.TrueVSize())

	if !linalg.Ready {
		fmt.Fprintln(stderr, "goport/cmd/ex1: linalg package is still a contract stub")
		return 1
	}

	essBdr := make([]int, m.MaxBdrAttribute())
	m.MarkExternalBoundaries(essBdr)
	ess := fespace.EssentialTrueDofs(essBdr)

	b := fem.NewLinearForm(fespace)
	b.AddDomainLF(1)
	b.Assemble()

	x := fem.NewGridFunction(fespace)
	x.SetAll(0)

	a := fem.NewBilinearForm(fespace)
	a.AddDiffusion(1)
	a.Assemble()

	A, X, B := a.FormLinearSystem(ess, x, b)
	fmt.Fprintf(stdout, "Size of linear system: %d\n", A.Height())

	prec := linalg.NewGSSmoother(A)
	_, converged := linalg.PCG(A, prec, B, X, 1, 200, 1e-12, 0)
	if !converged {
		fmt.Fprintln(stderr, "goport/cmd/ex1: PCG did not converge")
		return 1
	}
	a.RecoverFEMSolution(X, b, x)
	return 0
}
