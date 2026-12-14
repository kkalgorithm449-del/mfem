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
// elements. The phase 4 branch replaces this stub.
package main

import (
	"flag"
	"fmt"
	"os"

	"mfem.org/goport/fem"
)

func main() {
	meshFile := flag.String("m", "", "Mesh file to use")
	order := flag.Int("o", 1, "Finite element order (only 1 is supported)")
	vis := flag.Bool("vis", false, "Accepted for compatibility; visualization is not opened")
	noVis := flag.Bool("no-vis", true, "Disable visualization")
	flag.Parse()
	_ = vis
	_ = noVis

	if !fem.Ready {
		fmt.Fprintln(os.Stderr, "goport/cmd/ex1: fem package is still a contract stub")
		os.Exit(2)
	}
	if *meshFile == "" {
		fmt.Fprintln(os.Stderr, "goport/cmd/ex1: -m mesh file is required")
		os.Exit(2)
	}
	if *order != 1 {
		fmt.Fprintf(os.Stderr, "goport/cmd/ex1: order %d is not implemented\n", *order)
		os.Exit(2)
	}
	fmt.Fprintf(os.Stderr, "goport/cmd/ex1: solver for %s is not implemented\n", *meshFile)
	os.Exit(2)
}
