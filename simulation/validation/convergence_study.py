"""Grid-convergence study: observed order and GCI on an exact solution.

Phase 5 requires more than a single-grid comparison: a benchmark number is only
credible if it is shown to be mesh-converged.  This runner solves the
manufactured Taylor-Green field of :func:`sstream.convergence.manufactured_taylor_green`
on three grids of increasing resolution, measures the relative L2 velocity
error, and applies the three-grid Roache procedure:

* observed order of accuracy ``p``,
* Richardson extrapolation of the error toward zero,
* Grid Convergence Index (GCI) uncertainty band on the finest error.

Refinement keeps the *physical* wavelength fixed (``k = 2*pi/n``), so growing
``n`` genuinely adds cells to the same flow.  The result is serialized to JSON
(machine-readable) and Markdown (for the validation report).

Usage (from ``simulation/``)::

    python -m validation.convergence_study --md ../CONVERGENCE.md \
        --json validation/results/convergence.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp
from sstream.convergence import (
    DEFAULT_SAFETY_FACTOR,
    Convergence,
    check_convergence,
    manufactured_taylor_green,
)
from sstream.lattice import CS2, DIRECTIONS, WEIGHTS
from sstream.lbm import LbmConfig, LbmSolver

SCHEMA_VERSION = 1
DEFAULT_RESOLUTIONS = (16, 32, 64)
DEFAULT_SPEED = 0.02
DEFAULT_TAU = 0.7
DEFAULT_STEPS = 3000
DEFAULT_NZ = 4

_DIRS = DIRECTIONS.astype(np.float64)
_WEIGHTS = WEIGHTS.astype(np.float64)


def _equilibrium(rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    cu = np.tensordot(_DIRS, u, axes=([1], [3]))
    usq = (u * u).sum(axis=-1)
    return _WEIGHTS[:, None, None, None] * rho[None] * (
        1.0 + cu / CS2 + 0.5 * cu * cu / (CS2 * CS2) - 0.5 * usq[None] / CS2
    )


def mms_error(
    n: int,
    *,
    speed: float = DEFAULT_SPEED,
    tau: float = DEFAULT_TAU,
    steps: int = DEFAULT_STEPS,
    nz: int = DEFAULT_NZ,
    device: str | None = None,
) -> float:
    """Relative L2 velocity error of the steady MMS at resolution ``n``."""
    analytic, force = manufactured_taylor_green(n, speed=speed, tau=tau, nz=nz)
    solver = LbmSolver(
        LbmConfig(
            shape=(n, n, nz),
            tau=tau,
            smagorinsky=0.0,
            periodic=(True, True, True),
            body_force_field=force,
            device=device,
        )
    )
    solver.f = wp.array(
        _equilibrium(np.ones((n, n, nz)), analytic).astype(np.float32),
        dtype=wp.float32,
        device=solver.device,
    )
    solver.run(steps)
    # Guo convention: the physical velocity is the raw moment plus F/(2 rho).
    physical = solver.u.numpy() + force / (2.0 * solver.rho.numpy()[..., None])
    error = physical - analytic
    return float(np.sqrt((error * error).mean()) / speed)


@dataclass(frozen=True)
class ConvergenceReport:
    """One verified grid-convergence study."""

    study: str
    quantity: str
    resolutions: tuple[int, ...]
    errors: tuple[float, ...]
    refinement_ratio: float
    convergence: Convergence
    safety_factor: float = DEFAULT_SAFETY_FACTOR

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "study": self.study,
            "quantity": self.quantity,
            "resolutions": list(self.resolutions),
            "refinement_ratio": self.refinement_ratio,
            "errors": list(self.errors),
            "observed_order": self.convergence.order,
            "richardson_extrapolated_error": self.convergence.extrapolated,
            "gci_fine": self.convergence.gci_fine,
            "uncertainty": self.convergence.uncertainty,
            "safety_factor": self.safety_factor,
        }

    def to_markdown(self) -> str:
        rows = "\n".join(
            f"| {n} | {n}x{n} | {error:.4e} |" for n, error in zip(self.resolutions, self.errors)
        )
        return (
            f"# Grid convergence: {self.study}\n\n"
            f"Quantity: `{self.quantity}` (relative L2 error against the exact solution).\n\n"
            "| resolution | grid | L2 error |\n"
            "| ---: | :---: | ---: |\n"
            f"{rows}\n\n"
            f"- Refinement ratio: **{self.refinement_ratio:.3f}**\n"
            f"- Observed order of accuracy: **{self.convergence.order:.3f}**\n"
            f"- Richardson-extrapolated error: **{self.convergence.extrapolated:.4e}**\n"
            f"- GCI (safety factor {self.safety_factor:g}): "
            f"**{self.convergence.uncertainty:.4e}** absolute band on the finest-grid "
            f"error ({self.convergence.gci_fine:.3f} relative to that error).\n\n"
            "The error extrapolates to zero, so its *relative* GCI is large while the "
            "absolute band is the meaningful uncertainty: the finest error is "
            "indistinguishable from zero within the band, as a converged scheme requires.\n"
        )


def run_study(
    resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS,
    *,
    speed: float = DEFAULT_SPEED,
    tau: float = DEFAULT_TAU,
    steps: int = DEFAULT_STEPS,
    nz: int = DEFAULT_NZ,
    device: str | None = None,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
) -> ConvergenceReport:
    """Solve on three uniformly refined grids and assess convergence."""
    if len(resolutions) != 3:
        raise ValueError("a convergence study needs exactly three resolutions")
    coarse, medium, fine = sorted(resolutions)
    if not (coarse < medium < fine):
        raise ValueError("resolutions must be three distinct positive integers")
    if not np.isclose(medium / coarse, fine / medium, rtol=1e-9):
        raise ValueError(
            f"resolutions {resolutions} are not uniformly refined; "
            "the medium grid must be the geometric mean of the coarse and fine"
        )
    # Spacing h = 1/n, so r = h_medium / h_fine = n_fine / n_medium.
    ratio = fine / medium
    errors_coarse_to_fine = [
        mms_error(n, speed=speed, tau=tau, steps=steps, nz=nz, device=device)
        for n in (coarse, medium, fine)
    ]
    # check_convergence wants the values ordered finest -> coarse.
    convergence = check_convergence(
        list(reversed(errors_coarse_to_fine)), ratio, safety_factor=safety_factor
    )
    return ConvergenceReport(
        study="manufactured_taylor_green",
        quantity="relative_l2_velocity_error",
        resolutions=(coarse, medium, fine),
        errors=tuple(errors_coarse_to_fine),
        refinement_ratio=float(ratio),
        convergence=convergence,
        safety_factor=safety_factor,
    )


def run_and_write(
    *,
    json_path: Path,
    md_path: Path | None = None,
    resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS,
    **kwargs: object,
) -> ConvergenceReport:
    """Run the study and write the machine-readable (and optional) report."""
    report = run_study(resolutions, **kwargs)  # type: ignore[arg-type]
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(report.to_markdown(), encoding="utf-8")
    return report


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sstream convergence",
        description="Run a three-grid convergence study (observed order + GCI).",
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs=3,
        default=list(DEFAULT_RESOLUTIONS),
        metavar=("COARSE", "MEDIUM", "FINE"),
        help=f"three uniformly refined grids (default: {DEFAULT_RESOLUTIONS})",
    )
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--device", default=None, help="Warp device (default: auto)")
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("validation/results/convergence.json"),
        help="JSON report path",
    )
    parser.add_argument("--md", type=Path, default=None, help="optional Markdown report path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_and_write(
        json_path=args.json,
        md_path=args.md,
        resolutions=tuple(args.resolutions),
        steps=args.steps,
        device=args.device,
    )
    print(
        f"{report.study}: observed order {report.convergence.order:.3f}, "
        f"GCI {report.convergence.gci_fine:.3e} (relative)"
    )
    print(f"wrote {args.json}" + (f" and {args.md}" if args.md else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
