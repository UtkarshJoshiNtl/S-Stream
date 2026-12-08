"""Quantify the staircase (voxel) error of curved boundaries.

S-Stream represents a solid as a boolean mask, so a sphere or cylinder is a
staircase of full cells.  The *local* boundary position is therefore only
first-order accurate: the true surface can lie anywhere within half a cell of
the staircase.  This module measures the consequence across resolutions so the
error is documented instead of hidden.

It reports, for a fixed physical body (diameter fixed as a fraction of the
domain, so refining the grid really adds cells):

* the averaged relative error of the discretized **volume** (sphere) and
  **area** (cylinder) against the exact analytic value,
* the observed order of that error on the three finest grids, and
* the first-order **local boundary position bound** ``sqrt(3)/(2 n)`` cells.

The volume error is averaged over sub-cell offsets: a single grid alignment can
cancel the error by accident, which is exactly the trap a one-grid comparison
falls into.  Averaging makes the trend monotone and reproducible.

Because the boundary position is first-order, forces on curved bodies carry a
resolution-dependent error that is not captured by a straight-wall tolerance.
Curved-geometry force coefficients are therefore **Tier C** in the validation
suite, and the validity envelope requires at least 10 cells across the body.

Usage (from ``simulation/``)::

    python -m validation.curved_boundary --md ../CURVED_BOUNDARY.md \
        --json validation/results/curved_boundary.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sstream.convergence import observed_order

SCHEMA_VERSION = 1
DEFAULT_RESOLUTIONS = (16, 32, 64, 128)
DEFAULT_TRIALS = 64
# Body diameter as a fraction of the domain (radius = 0.25 n).  Fixed for all
# resolutions so each refinement represents the *same* physical body.
BODY_FRACTION = 0.25
_RNG_SEED = 0


def _grid(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64)


def sphere_volume_error(n: int, *, trials: int = DEFAULT_TRIALS) -> float:
    """Averaged relative volume error of a voxelized sphere on an ``n^3`` grid."""
    if n < 4 or trials < 1:
        raise ValueError("n must be >= 4 and trials >= 1")
    radius = BODY_FRACTION * n
    exact = 4.0 / 3.0 * np.pi * radius**3
    coord = _grid(n)
    rng = np.random.default_rng(_RNG_SEED)
    errors = np.empty(trials, dtype=np.float64)
    for trial in range(trials):
        ox, oy, oz = rng.random(3)
        dx = (coord[:, None, None] - (n / 2.0 + ox)) ** 2
        dy = (coord[None, :, None] - (n / 2.0 + oy)) ** 2
        dz = (coord[None, None, :] - (n / 2.0 + oz)) ** 2
        volume = float(np.count_nonzero(dx + dy + dz <= radius * radius))
        errors[trial] = abs(volume - exact) / exact
    return float(errors.mean())


def cylinder_area_error(n: int, *, trials: int = DEFAULT_TRIALS) -> float:
    """Averaged relative area error of a voxelized cylinder cross-section."""
    if n < 4 or trials < 1:
        raise ValueError("n must be >= 4 and trials >= 1")
    radius = BODY_FRACTION * n
    exact = np.pi * radius * radius
    coord = _grid(n)
    rng = np.random.default_rng(_RNG_SEED)
    errors = np.empty(trials, dtype=np.float64)
    for trial in range(trials):
        ox, oy = rng.random(2)
        dx = (coord[:, None] - (n / 2.0 + ox)) ** 2
        dy = (coord[None, :] - (n / 2.0 + oy)) ** 2
        area = float(np.count_nonzero(dx + dy <= radius * radius))
        errors[trial] = abs(area - exact) / exact
    return float(errors.mean())


def local_position_bound(n: int) -> float:
    """Worst-case boundary offset in cells (half the voxel diagonal)."""
    return float(np.sqrt(3.0) / (2.0 * n))


@dataclass(frozen=True)
class CurvedBoundaryReport:
    """Measured staircase error and the documented first-order bound."""

    resolutions: tuple[int, ...]
    sphere_volume_errors: tuple[float, ...]
    cylinder_area_errors: tuple[float, ...]
    trials: int
    sphere_order: float
    cylinder_order: float
    refinement_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "resolutions": list(self.resolutions),
            "trials": self.trials,
            "refinement_ratio": self.refinement_ratio,
            "sphere_volume_errors": list(self.sphere_volume_errors),
            "cylinder_area_errors": list(self.cylinder_area_errors),
            "sphere_observed_order": self.sphere_order,
            "cylinder_observed_order": self.cylinder_order,
            "local_position_bound_finest": local_position_bound(self.resolutions[-1]),
        }

    def to_markdown(self) -> str:
        sphere_rows = "\n".join(
            f"| {n} | {error:.4e} | {local_position_bound(n):.4f} |"
            for n, error in zip(self.resolutions, self.sphere_volume_errors)
        )
        cylinder_rows = "\n".join(
            f"| {n} | {error:.4e} | {local_position_bound(n):.4f} |"
            for n, error in zip(self.resolutions, self.cylinder_area_errors)
        )
        return (
            "# Curved-boundary (staircase) error\n\n"
            f"Body diameter = {2 * BODY_FRACTION:.0%} of the domain; errors averaged "
            f"over {self.trials} sub-cell offsets.\n\n"
            "## Sphere: relative volume error\n\n"
            "| resolution | error | local position bound (cells) |\n"
            "| ---: | ---: | ---: |\n"
            f"{sphere_rows}\n\n"
            "## Cylinder: relative cross-section area error\n\n"
            "| resolution | error | local position bound (cells) |\n"
            "| ---: | ---: | ---: |\n"
            f"{cylinder_rows}\n\n"
            f"- Sphere observed order (finest triplet): **{self.sphere_order:.3f}**\n"
            f"- Cylinder observed order (finest triplet): **{self.cylinder_order:.3f}**\n"
            f"- Refinement ratio: **{self.refinement_ratio:.3f}**\n\n"
            "Integrated volume/area errors can decay faster than first order because "
            "the voxel errors cancel over the surface.  The **local boundary position** "
            "cannot: the true surface lies within `sqrt(3)/(2n)` cells of the staircase, "
            "so curved-geometry forces are first-order and resolution-dependent.  They "
            "are reported as **Tier C** and should not be used as quantitative design "
            "numbers; the validity envelope requires at least 10 cells across the body.\n"
        )


def run_study(
    resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS,
    *,
    trials: int = DEFAULT_TRIALS,
) -> CurvedBoundaryReport:
    """Measure the staircase error on a sequence of uniformly refined grids."""
    if len(resolutions) < 3:
        raise ValueError("a curved-boundary study needs at least three resolutions")
    ordered = tuple(sorted(resolutions))
    if len(set(ordered)) != len(ordered):
        raise ValueError("resolutions must be distinct")
    order_ns = ordered[-3:]
    if not np.isclose(order_ns[1] / order_ns[0], order_ns[2] / order_ns[1], rtol=1e-9):
        raise ValueError(f"finest resolutions {order_ns} are not uniformly refined")

    sphere = tuple(sphere_volume_error(n, trials=trials) for n in ordered)
    cylinder = tuple(cylinder_area_error(n, trials=trials) for n in ordered)
    ratio = order_ns[2] / order_ns[1]
    # observed_order wants fine, medium, coarse.
    sphere_order = observed_order(list(sphere)[::-1][:3], ratio)
    cylinder_order = observed_order(list(cylinder)[::-1][:3], ratio)
    return CurvedBoundaryReport(
        resolutions=ordered,
        sphere_volume_errors=sphere,
        cylinder_area_errors=cylinder,
        trials=trials,
        sphere_order=sphere_order,
        cylinder_order=cylinder_order,
        refinement_ratio=float(ratio),
    )


def run_and_write(
    *,
    json_path: Path,
    md_path: Path | None = None,
    resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS,
    trials: int = DEFAULT_TRIALS,
) -> CurvedBoundaryReport:
    report = run_study(resolutions, trials=trials)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(report.to_markdown(), encoding="utf-8")
    return report


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sstream curved-boundary",
        description="Measure the staircase error of voxelized curved boundaries.",
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=list(DEFAULT_RESOLUTIONS),
        help=f"grid resolutions (default: {DEFAULT_RESOLUTIONS})",
    )
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("validation/results/curved_boundary.json"),
    )
    parser.add_argument("--md", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_and_write(
        json_path=args.json,
        md_path=args.md,
        resolutions=tuple(args.resolutions),
        trials=args.trials,
    )
    print(
        f"sphere order {report.sphere_order:.3f}, cylinder order "
        f"{report.cylinder_order:.3f}; local bound "
        f"{local_position_bound(report.resolutions[-1]):.4f} cells"
    )
    print(f"wrote {args.json}" + (f" and {args.md}" if args.md else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
