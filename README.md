# S-Stream

[![CI](https://github.com/UtkarshJoshiNtl/S-Stream/actions/workflows/test.yml/badge.svg)](https://github.com/UtkarshJoshiNtl/S-Stream/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/sstream-studio.svg)](https://pypi.org/project/sstream-studio/)
[![physics: validated for low-Re canonical cases only](https://img.shields.io/badge/physics-validated%20low--Re%20only-orange)](https://github.com/UtkarshJoshiNtl/S-Stream#validation)
[![not validated for high Reynolds](https://img.shields.io/badge/high--Re-not%20validated-red)](https://github.com/UtkarshJoshiNtl/S-Stream#limitations)
[![GPU: NVIDIA Warp](https://img.shields.io/badge/GPU-NVIDIA%20Warp-76B900?logo=nvidia&logoColor=white)](https://nvidia.github.io/warp/)
[![solver: D3Q19 LBM + Smagorinsky](https://img.shields.io/badge/solver-D3Q19%20LBM%20%2B%20Smagorinsky-blue)](https://github.com/UtkarshJoshiNtl/S-Stream)

S-Stream is a headless wind-tunnel solver for surface meshes. It voxelizes an
STL/OBJ/PLY model into a Cartesian grid, runs a D3Q19 lattice-Boltzmann
simulation with Smagorinsky LES on an NVIDIA GPU through
[NVIDIA Warp](https://nvidia.github.io/warp/), and writes a PDF report with
force coefficients, field slices, and streamlines. There is no GUI: you run
one command, it prints progress, and it writes files.

## Sample report

Sphere, Final grid + high quality (8.9M cells, converged at step 15,540).
Pages 1–4 of the report; page 5 (setup) omitted.

![Sphere report pages 1-4](docs/images/sphere_report.png)

## CLI

```sh
python -m pip install -e ./simulation
python simulation/scripts/generate_models.py   # writes the test STLs (gitignored)
python -m sstream.cli simulation/assets/3d-files/sphere.stl --preset preview --report --out results
```

The last command voxelizes the sphere, solves for at least five tunnel
flow-throughs, and writes `results/results.json`, `results/report.txt`,
`results/report.pdf`, and `results/figures/*.png`.

### Commands

```sh
# Solve a mesh
python -m sstream.cli MODEL.stl --preset preview --report --out results

# Validate the solver against known cases
python -m sstream.cli --validate --out validation-results
```

### Meshes

No meshes ship with the repo. Generate the built-in test shapes with
`scripts/generate_models.py` (writes STLs into `simulation/assets/3d-files/`,
gitignored), or bring your own STL/OBJ/PLY. Use `--decimate N` to reduce a
large mesh before voxelization.

### Flow and model

- `--speed MPS` — freestream speed (default 30 m/s)
- `--viscosity M2S` — kinematic viscosity
- `--reference-length M` — reference length for Re and Cd
- `--orient yaw,pitch,roll` — model orientation in degrees
- `--position-x/y/z M` — model placement in the tunnel
- `--model-length M` — override the model's reference length

### Resolution and runtime

- `--preset preview|final` — bundled grid + step budgets
- `--quality low|medium|high|ultra` — target cell count (overrides the
  preset grid, scales the step count)
- `--cells N` — exact target cell count
- `--convergence-tol 0.01` — stop early when the force window is steady
- `--snapshots DIR --snapshot-count N` — write velocity fields
- `--report` / `--pdf` — text and PDF reports
- `--moving-floor` — opt into the moving-floor wall (off by default; can be
  unstable for floor-mounted bodies)
- `--free-slip-walls` — explicit free-slip walls (the default)

## Validation

| Case | Metric | Measured | Reference | Status |
|------|--------|----------|-----------|--------|
| Plane Poiseuille flow | Max velocity error | 0.38% | Exact parabolic profile | Pass |
| Cylinder wake, Re = 100 | Cd | 1.583 | Measured baseline (confined, 13% blockage) | Pass |
| Cylinder wake, Re = 100 | Strouhal | 0.184 | Measured baseline | Pass |
| Cylinder wake, Re = 100 | Cl amplitude | 0.324 | Measured baseline | Pass |
| Sphere drag, Re = 100/200/300 | Cd | 1.456 / 1.071 / 0.912 | Measured regression baselines | Pass |
| Sphere drag, Re ≈ 100, tunnel walls | Cd | 1.182 | Johnson & Patel (1999), 1.087 | Pass (+8.8%) |

The "measured baseline" rows are regression tests: they pin this
implementation's output so a code change cannot silently move it. They are
not literature values, and the cylinder case is confined (13% blockage).
Nothing above Re ≈ 300 is validated.

## Limitations

- **The simulated Reynolds number is far below the requested one.** The
  viscosity-derived relaxation time sits under the stability floor, so runs
  use a tau floor and the effective Reynolds number is a few tens — not the
  millions a car at 30 m/s would have. Reports print both numbers and label
  every run "Low-Reynolds comparison".
- **Cd is not calibrated.** It is meaningful for comparing shapes and
  orientations of the same model at the same settings, not as a drag figure
  to quote against a wind-tunnel measurement.
- **Voxelization loses detail.** Thin panels, sharp edges, and features below
  the cell size are stair-stepped or dropped. Non-watertight meshes are
  repaired and the report says so.
- **The tunnel is confined.** Blockage is measured and reported but not
  corrected; wall interference is part of every number.
- **No high-Re validation.** At these grids the boundary layer is far below
  the cell size and the eddy-viscosity floor is doing real work.
- **The moving floor is opt-in** and can go unstable at floor/body corners.

## Roadmap

- Extend validation toward higher Reynolds numbers and the Ahmed/DrivAer
  bodies once the grid can resolve the boundary layer.
- Halve population memory (float16 storage, single-buffer streaming) to
  reach finer grids inside the VRAM budget.
- Replace voxelization with a higher-fidelity geometry representation
  (octree / level-set) so thin features survive.
- A non-reflecting outlet and a runtime Mach guard that pauses instead of
  warning.
- Windows packaging; the solver is developed on Linux and must run on
  Windows.

## Credits

- Johnson, T. A., & Patel, V. C. (1999). Flow past a sphere up to a
  Reynolds number of 300. *Journal of Fluid Mechanics*, 378, 19–70.
- Schafer, M., & Turek, S. (1996). Benchmark computations of laminar flow
  around a cylinder. *Notes on Numerical Fluid Mechanics*, 52, 547–566.
- The solver design was informed by
  [ProjectPhysX/FluidX3D](https://github.com/ProjectPhysX/FluidX3D). No
  FluidX3D source was copied; `docs/REFERENCES.md` records the license rules
  and the idea-by-idea accounting.

## LLM tools statement

Parts of this codebase were written with AI coding assistants. The physics
choices (lattice model, boundary conditions, force formulation, unit
conversions) were checked against the cited literature and the validation
tests above.
