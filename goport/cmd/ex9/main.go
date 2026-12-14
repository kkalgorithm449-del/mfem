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

// Command ex9 assembles the DG advection operator from MFEM example 9 on
// triangles. The operator is not symmetric, so this command does not call PCG.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"mfem.org/goport/fem/l2"
	"mfem.org/goport/mesh"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("ex9", flag.ContinueOnError)
	fs.SetOutput(stderr)
	meshFile := fs.String("m", "", "Mesh file to use")
	order := fs.Int("o", 0, "Finite element order (0 or 1)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *meshFile == "" {
		fmt.Fprintln(stderr, "goport/cmd/ex9: -m mesh file is required")
		return 1
	}
	if *order != 0 && *order != 1 {
		fmt.Fprintf(stderr, "goport/cmd/ex9: order %d is not supported\n", *order)
		return 1
	}

	m, err := mesh.ReadMeshFile(*meshFile)
	if err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex9: %v\n", err)
		return 1
	}
	space, err := l2.NewSpace(m, *order)
	if err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex9: %v\n", err)
		return 1
	}

	// M + K with velocity (1, 0) and inflow boundary value 0.
	A, err := l2.AssembleMassPlusAdvection(space, l2.Velocity{X: 1, Y: 0})
	if err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex9: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "Number of finite element unknowns: %d\n", space.TrueVSize())
	fmt.Fprintf(stdout, "Matrix height: %d\n", A.Height())
	return 0
}
