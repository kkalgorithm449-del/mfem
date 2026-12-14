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

// Command ex9 integrates the DG advection problem from MFEM example 9,
// du/dt + β·∇u = 0, by forward Euler on triangles. The weak form is
// M du/dt = K u. Each step solves the SPD mass system with CG. The advection
// matrix is not symmetric, so this command does not call PCG on it.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"mfem.org/goport/fem/l2"
	"mfem.org/goport/linalg"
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
	dt := fs.Float64("dt", 0.01, "Time step for forward Euler")
	tFinal := fs.Float64("t", 0.05, "Final time")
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
	fmt.Fprintf(stdout, "Number of finite element unknowns: %d\n", space.TrueVSize())

	// Constant initial state. Inflow boundary value stays 0. Velocity stays (1, 0).
	u := linalg.NewVector(space.TrueVSize())
	u.SetAll(1)
	if err := l2.ForwardEuler(space, u, l2.Velocity{X: 1, Y: 0}, *dt, *tFinal); err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex9: %v\n", err)
		return 1
	}
	norm, err := l2.L2Norm(space, u)
	if err != nil {
		fmt.Fprintf(stderr, "goport/cmd/ex9: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "L2 norm of u: %.16g\n", norm)
	return 0
}
