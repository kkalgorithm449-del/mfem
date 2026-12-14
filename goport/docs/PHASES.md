# Phase ownership

Branches start from `cursor/go-rewrite-contract-399a`. Each agent uses its own
git worktree and does not change the checkout at the repository root.

| Phase | Branch | Owns | Depends on |
| --- | --- | --- | --- |
| 0 | `cursor/go-phase0-golden-399a` | `goport/internal/golden/`, `goport/docs/GOLDEN.md`, extra files under `goport/testdata/`, `goport/scripts/` | contract only |
| 1 | `cursor/go-phase1-general-399a` | `goport/general/` | contract only |
| 2 | `cursor/go-phase2-linalg-399a` | `goport/linalg/` | contract only |
| 3 | `cursor/go-phase3-mesh-399a` | `goport/mesh/` | contract only |
| 4 | `cursor/go-phase4-fem-ex1-399a` | `goport/fem/`, `goport/cmd/ex1/` | public APIs of general, linalg, mesh |

Out of scope for these five branches: MPI, GPU, partial assembly, NURBS,
nonconforming AMR, static condensation, L2 / H(div) / H(curl), and orders
other than 1. Later phases pick those up after example 1 is numerically
correct.

When a package's required API is implemented and its tests pass, set that
package's `Ready` variable to `true`.
