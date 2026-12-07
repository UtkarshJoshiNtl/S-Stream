"""Simple CLI for running LBM simulations.

Usage:
    python -m sstream.cli spec.py --out results/
    python -m sstream.cli spec.py --steps 5000 --out results/
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

from .export import export_result
from .general import GeneralCancelled, GeneralPlan, run_general


def _load_spec(spec_path: Path) -> dict:
    """Load a Python spec file and extract domain, fluid, and plan."""
    spec_path = spec_path.resolve()
    if not spec_path.exists():
        raise FileNotFoundError(f"Spec file not found: {spec_path}")

    spec = importlib.util.spec_from_file_location("sstream_spec", spec_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec file: {spec_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    domain = getattr(module, "domain", None)
    fluid = getattr(module, "fluid", None)
    plan = getattr(module, "plan", None)

    if domain is None:
        raise ValueError("Spec file must define 'domain' (a Domain object)")
    if fluid is None:
        raise ValueError("Spec file must define 'fluid' (a Fluid object)")

    return {"domain": domain, "fluid": fluid, "plan": plan}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sstream",
        description="S-Stream LBM solver (GPU).",
    )
    parser.add_argument(
        "spec",
        help="Python spec file defining domain, fluid, and optional plan",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="number of steps (overrides plan.steps if plan is defined)",
    )
    parser.add_argument(
        "--u-lattice",
        type=float,
        default=None,
        help="lattice inlet speed (overrides plan.u_lattice if plan is defined)",
    )
    parser.add_argument(
        "--smagorinsky",
        type=float,
        default=None,
        help="LES coefficient (overrides plan.smagorinsky if plan is defined)",
    )
    parser.add_argument(
        "--out",
        default="results",
        help="output directory (default: ./results)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print full tracebacks instead of one-line error messages",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw[:1] == ["validate"]:
        from validation.run_all import main as validate_main

        return validate_main(raw[1:])
    args = _parse_args(raw)

    try:
        spec_data = _load_spec(Path(args.spec))
        domain = spec_data["domain"]
        fluid = spec_data["fluid"]
        plan = spec_data["plan"]

        # Build or override plan
        if plan is None:
            steps = args.steps or 5000
            u_lattice = args.u_lattice or 0.05
            smagorinsky = args.smagorinsky or 0.0

            plan = GeneralPlan(
                domain=domain,
                fluid=fluid,
                steps=steps,
                u_lattice=u_lattice,
                smagorinsky=smagorinsky,
                dye=True,
            )
        else:
            overrides = {}
            if args.steps is not None:
                overrides["steps"] = args.steps
            if args.u_lattice is not None:
                overrides["u_lattice"] = args.u_lattice
            if args.smagorinsky is not None:
                overrides["smagorinsky"] = args.smagorinsky

            if overrides:
                plan = replace(plan, **overrides)

        # Run the simulation
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Running spec: {args.spec}")
        print(f"Domain: {domain.shape.grid_shape}")
        print(f"Fluid: Re_input={fluid.reynolds:.2f}")
        print(f"Steps: {plan.steps}")

        result = run_general(
            plan,
            progress=lambda pct, msg: print(f"[{pct:3d}%] {msg}"),
        )

        # Export all data
        paths = export_result(result, Path(out_dir))

        # Save summary JSON
        summary = {
            "spec": str(args.spec),
            "domain_shape": domain.shape.grid_shape,
            "reynolds_input": float(result.reynolds_input),
            "reynolds_effective": float(result.reynolds_effective),
            "mach": float(result.mach),
            "tau": float(result.units.tau),
            "steps": result.steps,
            "elapsed_s": round(result.elapsed, 3),
            "device": result.device,
            "cd": float(result.cd),
            "cl": float(result.cl),
            "cd_std": float(result.cd_std),
            "cl_std": float(result.cl_std),
            "reference_area": float(result.reference_area),
            "blockage": float(result.blockage),
            "warnings": result.warnings,
            "converged": result.converged,
            "convergence_change": result.convergence_change,
        }

        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

        # Print summary
        print("\nResults:")
        print(f"  Steps: {result.steps}")
        print(f"  Elapsed: {result.elapsed:.2f}s")
        print(f"  Cd: {result.cd:.4f}")
        print(f"  Cl: {result.cl:.4f}")
        print(f"  Re_input: {result.reynolds_input:.2f}")
        print(f"  Re_effective: {result.reynolds_effective:.2f}")
        print(f"  Mach: {result.mach:.3f}")
        if result.warnings:
            print(f"  Warnings: {result.warnings}")

        print(f"\nExported to {out_dir}:")
        for name, path in paths.items():
            print(f"  {name}: {path}")
        print(f"  summary: {out_dir / 'summary.json'}")

        return 0

    except GeneralCancelled:
        print("solve cancelled", file=sys.stderr)
        return 2
    except Exception as exc:
        if args.debug:
            raise
        print(f"sstream: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
