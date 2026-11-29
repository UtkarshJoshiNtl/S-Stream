"""Headless solver front end: one mesh in, one result out.

Usage (Windows or Linux, same command)::

    sstream car.obj --preset preview --speed 30 --out results

No window, no OpenGL, no Qt.  The solve runs on the GPU via Warp and the
outputs are a JSON summary plus the same plain-text report the old app
showed.  Everything is written under ``--out`` so the command is safe to
run from any working directory, including from a frozen bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .lbm import (
    TUNNEL_OUTLET_MODE,
    TUNNEL_WALL_MODES,
    VALIDATION_WALL_MODES,
    pick_device,
)
from .mesh import DEFAULT_MODEL, build_model, load_surface
from .options import add_orientation_args, mesh_spec_from_args
from .snapshots import placement_dict
from .pipeline import SolvePlan, SolveCancelled, export_force_csv, run_case
from .preview import PRESETS
from .quality import (
    check_vram,
    cells_streamwise_for_target,
    format_bytes,
    grid_cells,
    resolve_target_cells,
)
from .report import summary
from .schema import FluidSpec, TunnelSpec
from .validation import run_all_validations, save_validation_results, print_validation_summary
from .voxelize import voxelize


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    presets = {p.name.lower(): p for p in PRESETS}
    parser = argparse.ArgumentParser(
        prog="sstream",
        description="S-Stream headless wind-tunnel solver (LBM, GPU).",
    )
    parser.add_argument(
        "mesh",
        nargs="?",
        default=str(DEFAULT_MODEL),
        help=f"surface mesh to solve (.obj/.stl/.ply; default: bundled Ahmed body)",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(presets),
        default="preview",
        help="resolution preset (default: preview)",
    )
    parser.add_argument("--speed", type=float, default=30.0, help="freestream m/s")
    parser.add_argument(
        "--viscosity", type=float, default=1.5e-5, help="kinematic viscosity m^2/s"
    )
    parser.add_argument(
        "--reference-length", type=float, default=1.2, help="reference length m"
    )
    parser.add_argument(
        "--model-length",
        type=float,
        default=None,
        help="placed longest model extent in metres (default: --reference-length)",
    )
    parser.add_argument(
        "--u-lattice", type=float, default=0.06, help="lattice inlet speed"
    )
    parser.add_argument(
        "--tau",
        type=str,
        default="0.6",
        metavar="TAU|auto",
        help="minimum relaxation time (default 0.6; 'auto' uses only the "
        "stability floor, matching the physical viscosity)",
    )
    add_orientation_args(parser)
    parser.add_argument(
        "--snapshots",
        metavar="DIR",
        help="write velocity snapshots (float16) into DIR during the solve",
    )
    parser.add_argument(
        "--snapshot-count",
        type=int,
        default=0,
        metavar="N",
        help="number of snapshots, spaced over the last 2 flow-throughs",
    )
    parser.add_argument(
        "--snapshot-dtype",
        choices=("float16", "float32"),
        default="float16",
        help="dtype for velocity snapshots (default float16; use float32 for higher precision)",
    )
    parser.add_argument(
        "--quality",
        choices=("low", "medium", "high", "ultra"),
        help="target cell count: low ~1M, medium ~3M, high ~9M, ultra ~17M "
        "(default: the --preset grid)",
    )
    parser.add_argument(
        "--cells",
        type=int,
        help="exact target cell count; overrides --quality",
    )
    parser.add_argument(
        "--smagorinsky", type=float, default=0.12, help="LES coefficient"
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="visual mode: pin tau/u_lattice/Smagorinsky for stable visuals (Cd not calibrated)",
    )
    parser.add_argument(
        "--convergence-tol",
        type=float,
        default=None,
        help="stop when relative drag-window change falls below this tolerance (e.g. 0.01)",
    )
    parser.add_argument(
        "--convergence-window",
        type=int,
        default=40,
        help="number of drag samples per convergence window (default: 40)",
    )
    parser.add_argument(
        "--out", default="results", help="output directory (default: ./results)"
    )
    parser.add_argument(
        "--decimate",
        type=int,
        default=None,
        metavar="TARGET_FACES",
        help="optionally decimate the input mesh toward TARGET_FACES triangles "
        "(default: off)",
    )
    parser.add_argument(
        "--save-fields",
        action="store_true",
        help="also write velocity/density/force fields as .npz",
    )
    parser.add_argument(
        "--export-csv",
        action="store_true",
        help="export force history as CSV file",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="write figures/*.png and report.pdf",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="write figures/*.png only",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="write report.pdf only",
    )
    wall_group = parser.add_mutually_exclusive_group()
    wall_group.add_argument(
        "--moving-floor",
        action="store_true",
        help="opt-in: moving floor tunnel walls (can be unstable for "
        "floor-mounted bodies; the default is free-slip on all walls)",
    )
    wall_group.add_argument(
        "--free-slip-walls",
        action="store_true",
        help="use free-slip on all tunnel walls (same as the default; kept "
        "for explicitness)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="run validation cases (Poiseuille, cylinder) instead of solving",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print full tracebacks instead of one-line error messages",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if bool(args.snapshots) != bool(args.snapshot_count):
        print("sstream: --snapshots DIR and --snapshot-count N must be used together",
              file=sys.stderr)
        return 1

    # Validation mode
    if args.validate:
        device = pick_device()
        print(f"Running validation cases on {device}...")

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        results = run_all_validations(device=device, output_dir=out_dir)
        print_validation_summary(results)

        output_file = save_validation_results(results, out_dir)
        print(f"\nValidation results saved to {output_file}")
        print(f"Force history CSV: {out_dir / 'cylinder_force_history.csv'}")

        # Return 0 if all passed, 1 if any failed
        return 0 if all(r.passed for r in results) else 1

    preset = next(p for p in PRESETS if p.name.lower() == args.preset)
    device = pick_device()
    u_lattice = args.u_lattice
    smagorinsky = args.smagorinsky
    if args.tau.strip().lower() == "auto":
        min_tau = 0.0
    else:
        try:
            min_tau = float(args.tau)
        except ValueError:
            print(f"sstream: --tau must be a number or 'auto', got {args.tau!r}",
                  file=sys.stderr)
            return 1
        if min_tau < 0.0:
            print("sstream: --tau must be >= 0", file=sys.stderr)
            return 1
    wall_modes = (
        VALIDATION_WALL_MODES
        if args.free_slip_walls
        else (TUNNEL_WALL_MODES if args.moving_floor else None)
    )
    target = resolve_target_cells(args.quality, args.cells)
    
    surface = load_surface(args.mesh, decimate=args.decimate)
    spec = mesh_spec_from_args(args)
    model_length = args.model_length if args.model_length is not None else args.reference_length
    base = TunnelSpec.from_model_fraction(model_length, spec.fraction)
    if target is not None:
        tunnel = base.with_resolution(cells_streamwise_for_target(base, target))
        preset = replace(
            preset,
            # The preset name alone would mislabel a custom grid; keep the
            # base name but mark the override so reports stay honest.
            name=f"{preset.name}+custom",
            cells_streamwise=tunnel.cells_streamwise,
            steps=max(1, round(preset.steps * tunnel.cells_streamwise / preset.cells_streamwise)),
        )
    else:
        tunnel = base.with_resolution(preset.cells_streamwise)
    spec = replace(
        spec,
        transform=replace(spec.transform, position_x=spec.transform.position_x * tunnel.length / 6.0),
    )
    cells = grid_cells(tunnel)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        build = build_model(surface, spec, tunnel)
        for warning in build.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        placed = np.asarray(build.mesh.bounds, dtype=float).reshape(3, 2)
        placed_extent = placed[:, 1] - placed[:, 0]
        bbox_blockage = (
            placed_extent[1] * placed_extent[2] / (tunnel.width * tunnel.height)
        )
        print(
            f"Placed        {placed_extent[0]:.2f} x {placed_extent[1]:.2f} x "
            f"{placed_extent[2]:.2f} m, bbox blockage {bbox_blockage:.1%}"
        )
        vram = check_vram(cells, device)
        free_text = (
            f" of {format_bytes(vram[1])} free on {device}"
            if vram is not None
            else " (free device memory unavailable)"
        )
        print(
            f"Grid          {tunnel.grid_shape[0]} x {tunnel.grid_shape[1]} x "
            f"{tunnel.grid_shape[2]}  ({cells:,} cells)"
        )
        print(f"VRAM est      {format_bytes(vram[0])}{free_text}" if vram else "VRAM est      unavailable")
        mask = voxelize(build.mesh, tunnel)
        if mask.empty:
            raise ValueError("voxelization produced no solid cells")

        fluid = FluidSpec(
            speed=args.speed,
            kinematic_viscosity=args.viscosity,
            reference_length=args.reference_length,
        )
        placement = (
            placement_dict(args.mesh, spec, build)
            if args.snapshots
            else None
        )
        plan = SolvePlan(
            mask=mask,
            tunnel=tunnel,
            fluid=fluid,
            preset=preset,
            u_lattice=u_lattice,
            smagorinsky=smagorinsky,
            visual=args.visual,
            convergence_tol=args.convergence_tol,
            convergence_window=args.convergence_window,
            wall_modes=wall_modes,
            min_tau=min_tau,
            dye=bool(args.report or args.figures or args.pdf or args.save_fields),
            snapshots_dir=args.snapshots,
            snapshot_count=args.snapshot_count,
            snapshot_dtype=args.snapshot_dtype,
            placement=placement,
        )

        start = time.perf_counter()
        result = run_case(
            plan,
            progress=lambda pct, msg: print(
                f"\r{solve_label(pct, msg)}", end="", flush=True
            ),
        )
        print()

        # Surface geometry for the report cover pages: the placed/oriented
        # triangles plus stats of the file as loaded.
        placed_faces = np.asarray(build.mesh.faces, dtype=np.int64).reshape(-1, 4)[:, 1:]
        result.mesh_points = np.asarray(build.mesh.points, dtype=np.float64)
        result.mesh_faces = placed_faces.astype(np.int64)
        placed_bounds = np.asarray(build.mesh.bounds, dtype=float).reshape(3, 2)
        watertight = bool(getattr(surface, "is_manifold", False))
        try:
            volume = float(surface.volume) if watertight else None
        except Exception:
            volume = None
        result.mesh_stats = {
            "vertices": int(surface.n_points),
            "faces": int(surface.n_cells),
            "source_surface_area": float(surface.area),
            "placed_surface_area_m2": float(build.mesh.area),
            "volume": volume,
            "watertight": watertight,
            "extents": (placed_bounds[:, 1] - placed_bounds[:, 0]).tolist(),
            "bounds_min": placed_bounds[:, 0].tolist(),
            "bounds_max": placed_bounds[:, 1].tolist(),
        }

        text = summary(result, Path(args.mesh).name, visual=args.visual)
        (out_dir / "report.txt").write_text(text, encoding="utf-8")

        payload = {
            "mesh": str(args.mesh),
            "preset": preset.name,
            "preset_base": args.preset,
            "target_cells": target,
            "cells": result.cells,
            "solid_cells": result.mask.solid_count,
            "reynolds": float(result.reynolds),
            "steps": result.steps,
            "elapsed_s": round(result.elapsed, 3),
            "device": result.device,
            "warnings": result.warnings,
            # Solver provenance: everything needed to reproduce or audit the
            # run without re-reading the code.
            "visual": bool(args.visual),
            "u_lattice": float(result.units.u_lattice),
            "tau": float(result.units.tau),
            "smagorinsky": float(result.units.smagorinsky),
            "dx_m": float(result.units.dx),
            "dt_s": float(result.units.dt),
            "viscosity_clamped": bool(result.units.viscosity_clamped),
            "freestream_lattice": float(result.freestream_lattice),
            "freestream_lattice_secondary": float(result.freestream_lattice_secondary),
            "freestream_probe_x": int(result.freestream_probe_x),
            "freestream_probe_x_secondary": int(result.freestream_probe_x_secondary),
            "blockage": float(result.blockage),
            "wall_modes": dict(result.wall_modes),
            "outlet_mode": TUNNEL_OUTLET_MODE,
            "convergence_tol": result.convergence_tol,
            "converged": result.converged,
            "warmup_mlups": float(result.warmup_mlups),
        }
        if not args.visual:
            payload.update(
                {
                    "cd": float(result.cd),
                    "cl": float(result.cl),
                    "cl_amplitude": float(result.cl_amplitude),
                    "cd_std": float(result.cd_std),
                    "cl_std": float(result.cl_std),
                    "effective_reynolds": float(result.effective_reynolds),
                    "reference_area_m2": float(result.reference_area),
                    "cd_area_m2": float(result.cd * result.reference_area),
                    "drag_force_n": float(
                        result.force[0]
                        * result.fluid.density
                        * result.units.dx**4
                        / result.units.dt**2
                    ),
                }
            )
        if result.snapshot_dir:
            payload["snapshots"] = {
                "dir": result.snapshot_dir,
                "steps": result.snapshot_steps,
                "bytes": result.snapshot_bytes,
            }
        (out_dir / "results.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        if args.save_fields:
            np.savez_compressed(
                out_dir / "fields.npz",
                velocity=result.velocity,
                density=result.density,
                vorticity=result.vorticity,
                force=result.force,
            )
        if args.export_csv:
            csv_path = export_force_csv(result, out_dir / "force_history.csv")
            print(f"Wrote {csv_path}")
        if args.report or args.figures or args.pdf:
            try:
                from . import reporting

                reporting.write_report(
                    result,
                    out_dir,
                    model_name=Path(args.mesh).name,
                    save_figures=args.report or args.figures,
                    save_pdf=args.report or args.pdf,
                )
            except Exception as exc:
                if args.debug:
                    raise
                print(f"warning: report generation failed: {exc}", file=sys.stderr)
        print(text)
        print(f"\nWrote {out_dir / 'results.json'} and {out_dir / 'report.txt'}")
        return 0
    except SolveCancelled:
        print("solve cancelled", file=sys.stderr)
        return 2
    except Exception as exc:  # CLI boundary: one clean message, exit code 1
        if args.debug:
            raise
        print(f"sstream: {exc}", file=sys.stderr)
        return 1


def solve_label(percent: int, message: str) -> str:
    return f"[{percent:3d}%] {message}"


if __name__ == "__main__":
    raise SystemExit(main())
