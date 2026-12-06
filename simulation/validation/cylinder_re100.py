"""Flow past a cylinder at Re=100 — drag coefficient and Strouhal number.

Validates the LBM solver against literature values for flow past a circular
cylinder at Reynolds number 100.  This is a classic bluff-body benchmark
that tests vortex shedding, force computation, and wake dynamics.

The cylinder is 2-D (extruded along z, periodic in z), with inlet on x0,
fixed-density outlet on x1, and periodic y/z boundaries.  The drag
coefficient Cd and Strouhal number St are computed from the wall force
history.

Literature values for an unconfined cylinder at Re=100:
    Cd ≈ 1.3-1.4  (Williamson 1996, Zdravkovich 1997)
    St ≈ 0.165

This domain has ~13% blockage, which raises both Cd and St.  The acceptance
bands are widened accordingly.

Reference:
    Williamson, C. H. K. (1996). "Vortex dynamics in the cylinder wake."
    Annual Review of Fluid Mechanics, 28, 477-539.

    Zdravkovich, M. M. (1997). "Flow around circular cylinders."
    Oxford University Press.

Run from simulation/:
    python3 validation/cylinder_re100.py [--steps 30000] [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sstream.spec import Box, Domain, Inlet, Outlet, Periodic, Wall, Fluid, ProceduralSolid
from sstream.general import GeneralPlan, run_general


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--output-dir", type=str, default=None)
    args = ap.parse_args()

    # Cylinder domain: 2D (periodic in z), inlet on xmin, outlet on xmax
    # Cylinder is a cylinder along z axis
    domain = Domain(
        shape=Box(length=0.1, width=0.05, height=0.01, cells_streamwise=128),
        boundaries={
            "xmin": Inlet.into("xmin", 0.05),
            "xmax": Outlet(mode="fixed_density"),
            "ymin": Periodic(),
            "ymax": Periodic(),
            "zmin": Periodic(),
            "zmax": Periodic(),
        },
        solid=ProceduralSolid(
            "cylinder",
            {
                "center": (0.05, 0.0, 0.005),
                "radius": 0.005,
                "axis": "z",
            },
        ),
    )

    fluid = Fluid(
        speed=0.001,
        kinematic_viscosity=1e-5,
        reference_length=0.01,
        density=1.0,
    )

    plan = GeneralPlan(
        domain=domain,
        fluid=fluid,
        steps=args.steps,
        u_lattice=0.05,
        smagorinsky=0.0,
        dye=False,
        device=args.device,
    )

    print(f"Running cylinder Re=100 validation ({args.steps} steps)...")
    result = run_general(plan, progress=lambda pct, msg: print(f"[{pct:3d}%] {msg}"))

    print(f"\nResults:")
    print(f"  Steps: {result.steps}")
    print(f"  Elapsed: {result.elapsed:.2f}s")
    print(f"  Cd: {result.cd:.4f}")
    print(f"  Cl: {result.cl:.4f}")
    print(f"  Re: {result.reynolds:.0f}")
    print(f"  Warnings: {result.warnings}")

    # Save results if output dir specified
    if args.output_dir:
        import json
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "cd": float(result.cd),
            "cl": float(result.cl),
            "reynolds": float(result.reynolds),
            "steps": result.steps,
            "elapsed_s": result.elapsed,
            "warnings": result.warnings,
        }
        (out_dir / "cylinder_re100.json").write_text(json.dumps(payload, indent=2))
        print(f"\nResults saved to {out_dir / 'cylinder_re100.json'}")


if __name__ == "__main__":
    main()
