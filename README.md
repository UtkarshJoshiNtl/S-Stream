# S-Stream

[![CI](https://github.com/UtkarshJoshiNtl/S-Stream/actions/workflows/test.yml/badge.svg)](https://github.com/UtkarshJoshiNtl/S-Stream/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/sstream-studio.svg)](https://pypi.org/project/sstream-studio/)
[![GPU: NVIDIA Warp](https://img.shields.io/badge/GPU-NVIDIA%20Warp-76B900?logo=nvidia&logoColor=white)](https://nvidia.github.io/warp/)
[![solver: D3Q19 LBM](https://img.shields.io/badge/solver-D3Q19%20LBM-blue)](https://github.com/UtkarshJoshiNtl/S-Stream)

S-Stream is a headless low-Reynolds-number LBM solver. It runs a D3Q19
lattice-Boltzmann simulation on an NVIDIA GPU through
[NVIDIA Warp](https://nvidia.github.io/warp/) and exports all simulation
data to standard formats for external visualization. Smagorinsky LES is
experimental and **not validated**: it is off by default at low Reynolds
number, and any run that enables it is automatically downgraded by the
validity envelope (`sstream/envelope.toml`).

## Quick Start

```sh
python -m pip install -e ./simulation
```

Create a spec file (see `simulation/examples/` for examples):

```python
from sstream.spec import Box, Domain, Inlet, Outlet, Wall, Fluid, ProceduralSolid
from sstream.general import GeneralPlan

domain = Domain(
    shape=Box(length=0.01, width=0.002, height=0.001, cells_streamwise=64),
    boundaries={
        "xmin": Inlet.into("xmin", 0.05),
        "xmax": Outlet(mode="fixed_density"),
        "ymin": Wall(kind="no_slip"),
        "ymax": Wall(kind="no_slip"),
        "zmin": Wall(kind="no_slip"),
        "zmax": Wall(kind="no_slip"),
    },
    solid=ProceduralSolid("sphere", {"center": (0.005, 0.0, 0.0005), "radius": 0.0003}),
)

fluid = Fluid(speed=0.001, kinematic_viscosity=1e-6, reference_length=0.001, density=1000.0)

plan = GeneralPlan(domain=domain, fluid=fluid, steps=5000, u_lattice=0.05, dye=True)
```

Run it:

```sh
python -m sstream.cli spec.py --out results/
```

This exports physical (SI) fields plus provenance:
- `velocity.npz` — velocity field [nx,ny,nz,3] in m/s
- `density.npz` — density field [nx,ny,nz] in kg/m^3
- `pressure.npz` — pressure field [nx,ny,nz] in Pa
- `cp.npz` — pressure coefficient [nx,ny,nz] (dimensionless)
- `vorticity.npz` — vorticity field [nx,ny,nz,3] in 1/s
- `dye.npz` — dye concentration [nx,ny,nz]
- `solid.npz` — solid mask [nx,ny,nz]
- `force_history.csv` — step,fx_N,fy_N,fz_N,cd,cl (forces in N)
- `metadata.json` — parameters, per-field units/ranges, `reynolds_input` vs
  `reynolds_effective`, Mach, `report_card`, and a separate lattice-unit block
- `summary.json` — quick summary
- `frames/` — field snapshots at `frame_every` cadence (if enabled), with
  `frames.json` manifest

No field mixes SI and lattice units: every array is SI and the metadata states
each unit, with lattice scales recorded separately for reproducibility.

## Spec Layer

The spec layer (`sstream.spec`) provides composable domain descriptions:

- `Box` — rectangular domain with physical dimensions
- `Boundary` — per-face boundary conditions (walls, inlets, outlets, periodic)
- `Driver` — body force or inlet velocity driver
- `Solid` — procedural solids (sphere, cylinder, arrays) or raw masks
- `Fluid` — fluid properties (speed, viscosity, density, reference length)

Inlets and outlets are independent per face; flow direction is not tied to any axis.

## Run Layer

The run layer (`sstream.run`) provides ready-made case builders:

- `run(domain, fluid, ...)` — solve any domain spec
- `channel(...)` — plane channel flow
- `cavity(...)` — lid-driven cavity
- `porous(...)` — flow through porous media

## General Pipeline

The general pipeline (`sstream.general`) runs any `Domain` spec with:

- Force history sampling (Cd, Cl traces)
- Dye advection (passive scalar visualization)
- Convergence detection (early stopping)
- Freestream probing (for force coefficient calculation)
- Unsteady analysis (Strouhal number, regime classification)
- Checkpoint/restart for long runs
- Frame timeline output (controlled-cadence field snapshots)
- Report card (`metadata.json` → `report_card`)

## Unsteady Analysis & Restart

`GeneralPlan` exposes the Phase 6 controls:

- `frame_every` — write a field snapshot every N steps (exported under `frames/`)
- `checkpoint_every` — write a solver checkpoint every N steps
- `checkpoint_dir` — directory for checkpoints (default: `./checkpoints`)
- `resume_from` — path to a checkpoint to continue from

`GeneralResult` reports:

- `regime` — `"steady"` or `"unsteady"` (from the lift trace)
- `strouhal`, `strouhal_uncertainty`, `shedding_cycles`, `shedding_frequency`
- `frame_steps`, `frame_data`, `checkpoint_steps`
- `report_card()` — machine-readable trustworthiness summary

## Export

The export module (`sstream.export`) writes all simulation data:

```python
from sstream.export import export_result

result = run_general(plan)
paths = export_result(result, out_dir)
```

## Validation

Validation is assertion-backed and machine-generated. Three reports live at
the repository root and are regenerated by the harness in
`simulation/validation/`:

- `VALIDATION.md` — benchmark cases (Stokes sphere, porous permeability,
  Tesla diode, cavity, cylinder, …) with per-case tolerances, uncertainty
  bands, and pass/fail verdicts
- `CONVERGENCE.md` — three-grid GCI study on a manufactured Taylor–Green
  solution (observed order ≈ 2.0)
- `CURVED_BOUNDARY.md` — staircase-error study for voxelized curved
  geometry

Each report has a JSON twin under `simulation/validation/results/` and the
tolerances are hash-locked in `simulation/validation/tolerances.lock`, so a
report cannot silently drift from the thresholds it claims to enforce.

## Limitations

- **Low Reynolds numbers only** — the target envelope is laminar,
  incompressible flow; the validated range is whatever the regenerated
  `VALIDATION.md` reports, not a marketing number.
- **Voxelized geometry** — solids are represented as boolean masks. Curved
  surfaces are stair-stepped, which is **first-order** accurate: the local
  boundary position error is bounded by `sqrt(3)/(2n)` cells for a body
  resolved by `n` cells, and force claims on curved bodies stay Tier C
  (see `CURVED_BOUNDARY.md`). The validity envelope requires ≥10 cells
  across the reference length for trustworthy coefficients.
- **Smagorinsky LES is not validated** — no eddy-viscosity run has been
  benchmarked against a reference; enabling it downgrades the result
  rather than refusing it
- **GPU required for solves** — uses NVIDIA Warp for CUDA acceleration; the
  fast CPU test suite runs without a GPU
- **No mesh input in v1** — use procedural solids or raw boolean masks; STL
  import is a future optional adapter, not a promise of CAD accuracy
- **No in-house visual layer** — the exported data contract is for external
  tools such as ParaView

## Credits

- Johnson, T. A., & Patel, V. C. (1999). Flow past a sphere up to a
  Reynolds number of 300. *Journal of Fluid Mechanics*, 378, 19–70.
- Schafer, M., & Turek, S. (1996). Benchmark computations of laminar flow
  around a cylinder. *Notes on Numerical Fluid Mechanics*, 52, 547–566.
- The solver design was informed by
  [ProjectPhysX/FluidX3D](https://github.com/ProjectPhysX/FluidX3D). No
  FluidX3D source was copied; `REFERENCES.md` records the license rules
  and the idea-by-idea accounting.

## LLM tools statement

Parts of this codebase were written with AI coding assistants. The physics
choices (lattice model, boundary conditions, force formulation, unit
conversions) were checked against the cited literature and the validation
tests above.
