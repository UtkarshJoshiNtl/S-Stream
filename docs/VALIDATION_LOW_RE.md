# Low-Reynolds-number validation against literature

This document records custom validation runs that reproduce published
benchmarks with the generalized-boundary-condition LBM solver.  The scripts
that produce these runs live in `simulation/validation/` (gitignored — they
are local, fully-custom reproductions, not shipped code).

---

## 1. Lid-driven cavity — Ghia, Ghia & Shin (1982), Re = 100

### Benchmark

The lid-driven cavity is the canonical 2-D incompressible-flow benchmark.
A square cavity has its top lid translating at uniform speed; all other
walls are stationary no-slip.  There is no closed-form solution, so the
reference is the tabulated numerical solution of:

> Ghia, U. K. N. G., Ghia, K. N., & Shin, C. T. (1982).
> *High-Re solutions for incompressible flow using the Navier-Stokes
> equations and a multigrid method.*
> Journal of Computational Physics, 48(3), 387-411.

We compare the **u-velocity along the vertical centreline** (x = 0.5),
normalised by the lid speed, against their Table I for Re = 100.

### Run specifications

| Parameter | Value |
|---|---|
| Solver | S-Stream D3Q19 LBM, BGK collision, no Smagorinsky (laminar) |
| Grid | 128 × 128 × 4 cells (2-D: thin z-depth, periodic in z) |
| Cavity side | 128 lattice cells |
| Lid speed `U` | 0.05 lattice units |
| Reynolds number | Re = U·L/ν = 100 |
| Kinematic viscosity ν (lattice) | 0.064 |
| Relaxation time τ | 0.692 |
| Time steps | 60 000 (steady state) |
| Device | NVIDIA GeForce RTX 2050 (CUDA, Warp 1.19.0) |

### Boundary conditions (the new per-face system)

| Face | BC | Detail |
|---|---|---|
| `y1` (lid, top) | moving wall | velocity `(0.05, 0, 0)` — tangential +x |
| `y0` (bottom) | no-slip wall | stationary |
| `x0`, `x1` (sides) | no-slip wall | stationary |
| `z0`, `z1` (depth) | periodic | thin 2-D slab |

This exercises the **per-face moving-wall velocity vector** — the lid moves
in +x while sitting on the `y1` face, a configuration the original
x-tied wind-tunnel solver could not express.

### Results

u-velocity along the vertical centreline, normalised by lid speed:

| y | LBM | Ghia Re=100 | abs err |
|---|---|---|---|
| 1.0000 | 0.97429 | 1.00000 | 0.02571 |
| 0.9766 | 0.84483 | 0.84123 | 0.00360 |
| 0.9688 | 0.79347 | 0.78871 | 0.00476 |
| 0.9609 | 0.74241 | 0.73722 | 0.00519 |
| 0.9531 | 0.69332 | 0.68717 | 0.00615 |
| 0.8516 | 0.23904 | 0.23151 | 0.00753 |
| 0.7344 | 0.00482 | 0.00332 | 0.00150 |
| 0.6172 | -0.13814 | -0.13641 | 0.00173 |
| 0.5000 | -0.20759 | -0.20581 | 0.00178 |
| 0.4531 | -0.21211 | -0.21090 | 0.00121 |
| 0.2813 | -0.15581 | -0.15662 | 0.00081 |
| 0.1719 | -0.10049 | -0.10150 | 0.00101 |
| 0.1016 | -0.06364 | -0.06434 | 0.00070 |
| 0.0703 | -0.04605 | -0.04775 | 0.00170 |
| 0.0625 | -0.04146 | -0.04192 | 0.00046 |
| 0.0547 | -0.03677 | -0.03717 | 0.00040 |
| 0.0000 | -0.00290 | 0.00000 | 0.00290 |

**Error metrics**

- Max absolute error: **0.02571** (at y = 1.0, the lid boundary cell)
- Mean absolute error: **0.00395** (~0.4 % of lid speed)

The largest deviation is at the lid itself, where the moving-wall boundary
condition is applied — a known, expected offset for bounce-back-style wall
treatment.  Away from the boundary the agreement is within ~0.005.

### How to reproduce

```bash
cd simulation
python3 validation/cavity_ghia.py --n 128 --nz 4 --steps 60000
```

The script is self-contained: it builds the domain, runs the solver, samples
the centreline, interpolates onto Ghia's tabulated y-points, and prints the
comparison table above.

---

## Notes on the generalized BC system

This validation is only possible because of the boundary-condition
generalization:

- **Per-face independence** — the lid is on `y1`, not `x0`; the original
  solver hard-coded inlet/outlet to the x-faces.
- **Vector moving-wall velocity** — the lid velocity `(0.05, 0, 0)` is a
  3-vector on a face whose normal is +y; the old scalar `moving_wall_speed`
  could not represent this.
- **Mixed BC kinds on one domain** — moving wall + no-slip walls + periodic
  depth coexist on the same run.

See `simulation/sstream/spec.py` and `simulation/sstream/run.py` for the
composable spec layer these runs are built on.
