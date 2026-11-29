# S-Stream

**Status: work in progress.** The solver runs end to end on an NVIDIA GPU and
writes a PDF report, but the physics is validated only for low-Reynolds
canonical cases (channel flow, cylinder and sphere wakes at Re ≤ ~300). It is
not validated for vehicle-scale or high-Reynolds flows. Every Cd it prints
should be read as a relative comparison between shapes, not as a drag
measurement.

## What it is

S-Stream is a headless wind-tunnel solver for surface meshes. It voxelizes an
STL/OBJ/PLY model into a Cartesian grid, runs a D3Q19 lattice-Boltzmann
simulation with Smagorinsky LES on an NVIDIA GPU through
[Warp](https://nvidia.github.io/warp/), and writes a PDF report with force
coefficients, field slices, and streamlines. There is no GUI: you run one
command, it prints progress, and it writes files.

The physics is D3Q19 lattice Boltzmann with half-way bounce-back walls, Guo
forcing, and a Smagorinsky-Lilly eddy-viscosity model. A CPU fallback exists
through Warp but is only practical for tiny grids.

## Quickstart

```sh
python -m pip install -e ./simulation
python simulation/scripts/generate_models.py   # writes the test STLs (gitignored)
python -m sstream.cli simulation/assets/3d-files/sphere.stl --preset preview --report --out results
```

The last command voxelizes the sphere, solves for at least five tunnel
flow-throughs, and writes `results/results.json`, `results/report.txt`,
`results/report.pdf`, and `results/figures/*.png`. On an RTX 2050 the preview
preset takes about two minutes.

To check the solver against cases with known answers:

```sh
python -m sstream.cli --validate --out validation-results
```

This runs plane Poiseuille flow against its exact solution and a cylinder
wake at Re = 100 against stored baselines.

Useful flags: `--preset final` for the fine grid (tens of minutes),
`--cells N` / `--quality low|medium|high|ultra` for explicit cell budgets,
`--speed`, `--viscosity`, `--reference-length` for the flow, `--orient` and
`--position-*` for model placement, `--snapshots DIR --snapshot-count N` for
velocity fields, `--convergence-tol 0.01` to stop early on a steady force, and
`--moving-floor` to opt into the moving-floor wall (off by default; it can be
unstable for floor-mounted bodies).

## Sample report

![Sphere report cover](docs/images/sphere_cover.png)

The PDF has four pages: a summary with the force coefficients and status
badges, the field slices and streamlines around the body, the Cd/Cl history
with the averaging window marked, and the setup plus an explicit limitations
list.

## What is validated

| Case | Metric | Measured | Reference | Status |
|------|--------|----------|-----------|--------|
| Plane Poiseuille flow | Max velocity error | 0.38% | Exact parabolic profile | Pass |
| Cylinder wake, Re = 100 | Cd | 1.583 | Measured baseline (confined, 13% blockage) | Pass |
| Cylinder wake, Re = 100 | Strouhal | 0.184 | Measured baseline | Pass |
| Cylinder wake, Re = 100 | Cl amplitude | 0.324 | Measured baseline | Pass |
| Sphere drag, Re = 100/200/300 | Cd | 1.456 / 1.071 / 0.912 | Measured regression baselines (periodic lateral walls) | Pass |
| Sphere drag, Re ≈ 100, tunnel walls | Cd | within 20% of 1.087 | Johnson & Patel (1999) | Pass |

Notes on the table:

- The cylinder and sphere "measured baseline" rows are regression tests: they
  pin this implementation's output so a code change cannot silently move it.
  They are not literature values. The cylinder case is confined (13%
  blockage) and uses a different normalization than the classic Schafer &
  Turek benchmark, so its Cd is not comparable to the unconfined Cd ≈ 1.3.
- The sphere-vs-literature row uses free-slip tunnel walls and compares
  against Johnson & Patel's Cd = 1.087 with a 20% tolerance. The measured
  value is printed by `tests/test_sphere_re100.py`.
- Nothing above Re ≈ 300 is validated. See `docs/audit/` for the run logs
  behind these numbers.

## Known problems

- **The simulated Reynolds number is far below the requested one.** For air
  at the default grid the viscosity-derived relaxation time is about 0.500002,
  which is under-resolved, so runs use a tau floor of 0.6. That makes the
  effective Reynolds number a few tens, not the 2.4 × 10⁶ a car at 30 m/s
  would have. Reports label every run "Low-Reynolds comparison" and print
  both the effective and the requested (not simulated) Reynolds number.
- **Cd is not calibrated.** It is meaningful for comparing shapes and
  orientations of the same model at the same settings. It is not a drag
  figure to quote against a wind-tunnel measurement.
- **Voxelization loses detail.** Thin panels, sharp edges, and features below
  the cell size are stair-stepped or dropped. The report prints the voxel
  count and warns when the mesh was not watertight.
- **The tunnel is confined.** Blockage is measured and reported but not
  corrected, and wall interference is part of every number.
- **The moving floor is opt-in.** `--moving-floor` gives the floor the inlet
  velocity, which suits floor-mounted bodies, but the audit runs showed it
  can go unstable at floor/body corners. The default is free-slip on all
  walls.
- **No high-Re validation.** At these grids the boundary layer is far below
  the cell size and the eddy-viscosity floor is doing real work.

## What I learned

The force calculation was the subtlest part. Momentum exchange across
bounce-back links counts the full population, so a body resting on a wall
felt the ambient lattice pressure (cs²ρ ≈ 0.33) with no balancing term from
the other side; Cl and Cz for floor-mounted bodies came out in the tens.
Subtracting the rest-state equilibrium population from each link fixed it
without changing the drag of a floating body.

Storing populations as `f[q, x, y, z]` instead of `f[x, y, z, q]` made the
streaming loads coalesce and was worth more than the occupancy tuning that
followed it (which was a null result). The outlet boundary matters too:
pinning density at the outlet keeps mass from accumulating in the closed
tunnel, and a probe plane one to two body lengths upstream of the body gives
a freestream measurement that differs from the nominal inlet speed by an
amount the report now states.

The validation methodology mattered as much as the solver. Regression
baselines separate "the code changed" from "the physics is wrong", and
printing the effective Reynolds number next to the requested one is what
made the tau-floor compromise visible instead of hidden.

## Roadmap

- Extend validation toward higher Reynolds numbers and the Ahmed/DrivAer
  bodies once the grid can resolve the boundary layer.
- Halve population memory (float16 storage, single-buffer streaming) to
  reach finer grids inside the VRAM budget.
- A non-reflecting outlet and a runtime Mach guard that pauses instead of
  warning.
- Windows packaging; the solver is developed on Linux and must run on
  Windows.

## References and credits

- Johnson, T. A., & Patel, V. C. (1999). Flow past a sphere up to a
  Reynolds number of 300. *Journal of Fluid Mechanics*, 378, 19–70.
- Schafer, M., & Turek, S. (1996). Benchmark computations of laminar flow
  around a cylinder. *Notes on Numerical Fluid Mechanics*, 52, 547–566.
- The solver design was informed by
  [ProjectPhysX/FluidX3D](https://github.com/ProjectPhysX/FluidX3D). No
  FluidX3D source was copied; `REFERENCES.md` records the license rules and
  the idea-by-idea accounting.
- `simulation/learnings.md` is the development journal; `docs/audit/` holds
  the validation run logs.

## LLM tools statement

Parts of this codebase were written with AI coding assistants. The physics
choices (lattice model, boundary conditions, force formulation, unit
conversions) were checked against the cited literature and the validation
tests above; the audit trail is in `docs/audit/` and `simulation/learnings.md`.
