#!/bin/sh
# Copyright (c) 2010-2025, Lawrence Livermore National Security, LLC. Produced
# at the Lawrence Livermore National Laboratory. All Rights reserved. See files
# LICENSE and NOTICE for details. LLNL-CODE-806117.
#
# This file is part of the MFEM library. For more information and source code
# availability visit https://mfem.org.
#
# MFEM is free software; you can redistribute it and/or modify it under the
# terms of the BSD-3 license. We welcome feedback and contributions, see file
# CONTRIBUTING.md for details.

# golden-ex1.sh — print the analytic example-1 oracle for center-quad.mesh.
#
# Usage (from the repository root or from goport/):
#   goport/scripts/golden-ex1.sh [path-to-ex1]
#
# The optional argument is a path to an already-built C++ examples/ex1 binary.
# This script does not build MFEM, does not edit sources, does not run the
# binary, and does not write refined.mesh or sol.gf. Go tests do not call it.
#
# Passing a binary does not disable refinement. Stock ex1 uniform-refines
# until the element count is at most 50000:
#
#   ref_levels = floor(log(50000/NE)/log(2)/dim)
#
# On testdata/center-quad.mesh (NE = 4, dim = 2) that is 6 levels, 16384
# elements, not the unrefined 5-vertex mesh. A reference for that mesh must
# skip the loop. See goport/docs/GOLDEN.md.
#
# Exit status is 0 when no binary is given and when the path is missing.

set -eu

cat <<'EOF'
Analytic expectation for goport/testdata/center-quad.mesh
Problem: order-1 H1, -Delta u = 1, u = 0 on the boundary.
Nodal values in mesh vertex order (vertex 0 through vertex 4):
  0
  0
  0
  0
  1/12 = 0.08333333333333333
Vertex 4 is the center, (0.5, 0.5). Vertices 0-3 are the corners and are 0.
PCG uses MFEM's squared-tolerance convention from goport/docs/ARCHITECTURE.md:
  CG and PCG take rtol and atol already squared (ex1 uses rtol = 1e-12).
  Internally MFEM calls SetRelTol(sqrt(rtol)) and SetAbsTol(sqrt(atol)).
  Stop when (B r, r) <= max((B r0, r0) * rtol, atol), with x = 0 when the
  solver is not in iterative mode. GSSmoother is one symmetric Gauss-Seidel
  sweep from 0.
EOF

if [ "$#" -ge 1 ]; then
	bin=$1
	printf '\n'
	if [ -e "$bin" ]; then
		cat <<EOF
Binary: $bin
This path does not by itself disable refinement. Stock examples/ex1 always
runs the uniform-refinement loop that keeps NE at most 50000. On
center-quad.mesh that loop does not leave the mesh at 5 vertices, so the
binary cannot be the unrefined reference unless that loop is removed first.
This script does not execute the binary.
EOF
	else
		printf 'No ex1 binary at: %s\n' "$bin"
		printf 'Nothing was run. The analytic note above is the oracle.\n'
	fi
fi

exit 0
