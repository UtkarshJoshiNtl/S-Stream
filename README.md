# S-Stream

[![CI](https://github.com/UtkarshJoshiNtl/S-Stream/actions/workflows/test.yml/badge.svg)](https://github.com/UtkarshJoshiNtl/S-Stream/actions/workflows/test.yml)

Small D3Q19 lattice-Boltzmann (LBM) solver I built. It is written in Python with [NVIDIA Warp](https://nvidia.github.io/warp/) and can run on CUDA or fallback on CPU.
The scope is low-Reynolds-number.

## Install

```sh
python -m pip install -e ./simulation
```

## Run

Create a spec file (see `simulation/examples/`):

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

```sh
python -m sstream.cli spec.py --out results/
```

## Output

The run exports data files (SI units) that can be opened in ParaView or Python:

- `velocity.npz`, `density.npz`, `pressure.npz`, `cp.npz`, `vorticity.npz`
- `dye.npz`, `solid.npz` (when present)
- `force_history.csv`
- `metadata.json`, `summary.json`
- `frames/` snapshots when `frame_every` is set

`metadata.json` records units, lattice settings, Reynolds/Mach values, and run provenance.

## Visualizing output

The `.npz` files are plain NumPy arrays, so you can plot them with matplotlib or load them in ParaView.
For the cylinder Re=20 example (`output/cylinder_re20/`), the most useful plots are:

- `force_history.png` (Cd/Cl vs step) — first check: shows convergence and the drag value to compare.
- `streamlines.png` / `wake_zoom.png` — shows the steady attached recirculation behind the cylinder (expected at Re=20).
- `cp.png` — pressure coefficient field (stagnation/suction pattern).
- `fields_overview.png` — speed, vorticity, dye side by side.
- `centerline_velocity.png` — wake deficit along the centerline.

Example (load a field):

```python
import numpy as np
v = np.load("output/cylinder_re20/velocity.npz")["velocity"]  # [nx,ny,nz,3], m/s
solid = np.load("output/cylinder_re20/solid.npz")["solid"]
```

## Validation

Validation is handled by `simulation/validation/` and recorded in [VALIDATION.md](VALIDATION.md).
The report includes tolerances, tiers, and provenance.

Current checked cases (see the report for numbers and limits):

| Case | Type | What it checks |
|---|---|---|
| Couette | analytic | linear profile (moving wall) |
| Poiseuille | analytic | parabolic profile + force balance |
| Taylor-Green | analytic | kinetic-energy decay / divergence |
| Lid-driven cavity (Re=100) | benchmark | centerline profiles vs Ghia et al. |
| Cylinder (Re=100) | benchmark | Cd/Strouhal sanity check (finite blockage noted) |
| Stokes sphere | benchmark | drag with approximate confinement correction (coarse) |
| Porous medium | benchmark | permeability ratio vs Kozeny-Carman correlation |
| Tesla valve | qualitative | reverse flow is not less resistive than forward (direction only) |

Notes:
- “Analytic” cases are the strongest evidence here.
- Benchmark/qualitative cases are sanity checks; read the tolerance and notes.
- The cylinder case uses a finite-blockage domain and a wide tolerance.
- The Tesla valve case checks direction, not a reference diodicity value.

To run:

```sh
cd simulation
python -m validation.run_all --list
python -m validation.run_all --quick
```

## Limitations

- Low-Reynolds-number, laminar flow only (BGK collision, weakly compressible LBM).
- Staircase (voxelized) geometry. Curved boundaries are first-order.
- No turbulence model, no MRT/TRT, no adaptive mesh refinement.
- No mesh import and no built-in GUI/visualization.

## License

MIT. See [LICENSE](LICENSE).

## Credits

- Johnson, T. A., & Patel, V. C. (1999). Flow past a sphere up to a Reynolds number of 300. *JFM*, 378, 19–70.
- Schäfer, M., & Turek, S. (1996). Benchmark computations of laminar flow around a cylinder. *Notes on Numerical Fluid Mechanics*, 52, 547–566.
- Ghia, U., Ghia, K. N., & Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method. *J. Comput. Phys.*, 48, 387–411.

## Deferred / TODO

- [ ] Add one grid-convergence table/plot to the README (analytic case).
- [ ] Better curved-boundary handling (or quantify error more clearly).
- [ ] MRT/TRT collision option.
- [ ] Simple visualization/export workflow examples (ParaView/Python).
- [ ] More careful benchmark setup (blockage/domain effects) where needed.
- [ ] Optional STL/mesh import.
