"""Derived fields and the numbers reported after a solve.

The LBM is weakly compressible, so pressure comes straight from density:
``p = cs^2 * rho``.

Nothing here imports Qt, Warp, or PyVista, so every conversion can be tested
with plain arrays.
"""

from __future__ import annotations

import numpy as np

from .lattice import CS2


def speed(velocity: np.ndarray) -> np.ndarray:
    """Velocity magnitude, ``(..., 3) -> (...)``."""
    return np.sqrt(np.sum(np.asarray(velocity) ** 2, axis=-1))


def vorticity(velocity: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Curl of the velocity field as ``(nx, ny, nz, 3)``.

    ``spacing`` is needed because a real tunnel grid has metres per cell; the
    solver itself is dimensionless.  Central differences on the cell centres
    are enough for a visual, and the same field drives the volume colours.
    """
    velocity = np.asarray(velocity, dtype=np.float32)
    vx, vy, vz = (velocity[..., i] for i in range(3))
    dvx = np.gradient(vx, *spacing, axis=(0, 1, 2))
    dvy = np.gradient(vy, *spacing, axis=(0, 1, 2))
    dvz = np.gradient(vz, *spacing, axis=(0, 1, 2))
    out = np.empty_like(velocity)
    out[..., 0] = dvz[1] - dvy[2]
    out[..., 1] = dvx[2] - dvz[0]
    out[..., 2] = dvy[0] - dvx[1]
    return out


def frontal_area(solid: np.ndarray, spacing: tuple[float, float, float]) -> float:
    """Area of the solid silhouette seen by the wind, in square metres.

    Every (y, z) column that contains any solid contributes one cell face.
    Using the silhouette instead of the wetted area is what makes ``Cd`` a
    conventional drag coefficient rather than a surface-area number.
    """
    silhouette = np.asarray(solid, dtype=bool).any(axis=0)
    return float(silhouette.sum()) * float(spacing[1]) * float(spacing[2])


def pressure_coefficient(
    density: np.ndarray,
    u_lattice: float,
    reference_density: float = 1.0,
) -> np.ndarray:
    """``Cp`` from the LBM equation of state relative to a reference density."""
    if u_lattice <= 0.0:
        return np.zeros_like(density, dtype=np.float32)
    return (CS2 * (np.asarray(density, dtype=np.float32) - reference_density)) / (
        0.5 * u_lattice * u_lattice
    )
