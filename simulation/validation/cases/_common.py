"""Shared helpers for the assertion-backed validation cases."""

from __future__ import annotations

from typing import Any

import numpy as np


def run_steps(solver: Any, steps: int) -> None:
    """Advance a solver, keeping the step loop in one obvious place."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    solver.run(steps)


def work_units(steps: int, shape: tuple[int, int, int]) -> int:
    """Cell updates performed by a run; used to reject hardcoded results."""
    return int(steps) * int(np.prod(shape))


def relative_l2(measured: np.ndarray, exact: np.ndarray) -> float:
    """L2 norm of the error, normalised by the exact solution's L2 norm."""
    numerator = float(np.sum((measured - exact) ** 2))
    denominator = float(np.sum(exact**2))
    return float(np.sqrt(numerator / denominator)) if denominator > 0.0 else 0.0


def periodic_divergence(velocity: np.ndarray) -> np.ndarray:
    """Divergence with centred differences on a periodic grid.

    ``velocity`` is ``(nx, ny, nz, 3)``.  The Taylor-Green domain is periodic
    on every axis, so wrapping differences avoid the one-sided edge error that
    ``np.gradient`` would introduce.
    """
    velocity = np.asarray(velocity, dtype=np.float64)
    ux = velocity[..., 0]
    uy = velocity[..., 1]
    uz = velocity[..., 2]
    div = 0.5 * (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0))
    div += 0.5 * (np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1))
    div += 0.5 * (np.roll(uz, -1, axis=2) - np.roll(uz, 1, axis=2))
    return div
