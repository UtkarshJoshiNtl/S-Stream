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


def frontal_area(
    solid: np.ndarray,
    spacing: tuple[float, float, float],
    axis: int = 0,
) -> float:
    """Projected frontal area of the solid silhouette, in square metres.

    ``axis`` is the flow/normal direction (0=x, 1=y, 2=z).  Every column
    along that axis that contains any solid contributes one cell face.
    """
    solid = np.asarray(solid, dtype=bool)
    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")
    silhouette = solid.any(axis=axis)
    axes = [i for i in range(3) if i != axis]
    cell_area = float(spacing[axes[0]]) * float(spacing[axes[1]])
    return float(silhouette.sum()) * cell_area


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


def strouhal_number(
    signal: np.ndarray,
    *,
    sample_steps: np.ndarray | list[int],
    reference_length_lattice: float,
    u_lattice: float,
    min_cycles: float = 2.0,
) -> float | None:
    """Dominant Strouhal number from a sampled force/lift signal.

    ``St = f * D / U`` where ``f`` is the dominant oscillation frequency in
    cycles per lattice time step, ``D`` is the reference length in lattice
    cells, and ``U`` is the lattice freestream speed.

    The signal should be the *lift* coefficient/force trace for a symmetric
    bluff body.  Drag oscillates at twice the shedding frequency and gives a
    misleading Strouhal number.

    Returns ``None`` when there is no usable oscillation (too few samples, no
    variation, or the peak is below the minimum-cycle threshold).
    """
    values = np.asarray(signal, dtype=np.float64)
    steps = np.asarray(sample_steps, dtype=np.float64)
    if values.size < 16 or steps.size != values.size:
        return None
    if u_lattice <= 0.0 or reference_length_lattice <= 0.0:
        return None

    # Uniform sampling is required for a simple FFT frequency axis.
    deltas = np.diff(steps)
    step_dt = float(np.median(deltas))
    if step_dt <= 0.0 or not np.allclose(deltas, step_dt, rtol=1e-3, atol=1e-6):
        return None

    # Use the tail so startup transients do not dominate the spectrum.
    tail = max(16, int(round(values.size * 0.6)))
    values = values[-tail:]
    values = values - float(np.mean(values))
    amplitude = float(np.sqrt(np.mean(values**2)))
    if amplitude <= 1e-12:
        return None

    window = np.hanning(values.size)
    spectrum = np.fft.rfft(values * window)
    freqs = np.fft.rfftfreq(values.size, d=step_dt)  # cycles per lattice step
    if freqs.size < 2:
        return None

    power = np.abs(spectrum) ** 2
    min_freq = min_cycles / (values.size * step_dt)
    valid = freqs >= min_freq
    if not np.any(valid):
        return None

    peak_index = int(np.argmax(power[valid]))
    peak_freq = float(freqs[valid][peak_index])
    peak_power = float(power[valid][peak_index])
    total_power = float(np.sum(power[valid]))
    if total_power <= 0.0 or peak_power / total_power < 0.1:
        return None

    return float(peak_freq * reference_length_lattice / u_lattice)
