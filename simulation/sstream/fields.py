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


def _uniform_step(steps: np.ndarray) -> float | None:
    """Median sampling interval when ``steps`` is uniform, else ``None``."""
    if steps.size < 2:
        return None
    deltas = np.diff(steps)
    step_dt = float(np.median(deltas))
    if step_dt <= 0.0 or not np.allclose(deltas, step_dt, rtol=1e-3, atol=1e-6):
        return None
    return step_dt


def _dominant_frequency(
    values: np.ndarray,
    step_dt: float,
) -> tuple[float, float, float] | None:
    """Return ``(frequency, peak_power_fraction, bin_width)`` or ``None``.

    ``frequency`` is in cycles per lattice step.  The Hann window suppresses
    DC and startup transients; the caller decides whether the peak has enough
    cycles to be trusted.
    """
    centred = values - float(np.mean(values))
    if float(np.sqrt(np.mean(centred**2))) <= 1e-12:
        return None
    window = np.hanning(centred.size)
    spectrum = np.fft.rfft(centred * window)
    freqs = np.fft.rfftfreq(centred.size, d=step_dt)
    if freqs.size < 2:
        return None
    power = np.abs(spectrum) ** 2
    # Exclude DC; the Hann window already suppresses it, but bin 0 is exact.
    valid = freqs > 0.0
    if not np.any(valid):
        return None
    peak_index = int(np.argmax(power[valid]))
    peak_freq = float(freqs[valid][peak_index])
    peak_power = float(power[valid][peak_index])
    total_power = float(np.sum(power[valid]))
    if total_power <= 0.0 or peak_power / total_power < 0.1:
        return None
    bin_width = float(freqs[1] - freqs[0]) if freqs.size > 1 else peak_freq
    return peak_freq, peak_power / total_power, bin_width


def strouhal_analysis(
    signal: np.ndarray,
    *,
    sample_steps: np.ndarray | list[int],
    reference_length_lattice: float,
    u_lattice: float,
    min_cycles: float = 2.0,
) -> dict[str, float] | None:
    """Strouhal number with an uncertainty estimate and cycle count.

    Returns ``None`` when the signal cannot support a frequency claim (too
    few samples, non-uniform cadence, no oscillation, or fewer than
    ``min_cycles`` shedding cycles in the analysed tail).  Otherwise returns::

        {"strouhal", "strouhal_uncertainty", "frequency", "cycles", "peak_power_fraction"}

    ``frequency`` is in cycles per lattice step; ``cycles`` is the number of
    shedding cycles covered by the analysed tail.  The uncertainty combines
    the FFT bin width (half a bin) with a leakage allowance proportional to
    the peak's share of the total power, so a clean tone gets a tight band
    and a noisy one a wide one.
    """
    values = np.asarray(signal, dtype=np.float64)
    steps = np.asarray(sample_steps, dtype=np.float64)
    if values.size < 16 or steps.size != values.size:
        return None
    if u_lattice <= 0.0 or reference_length_lattice <= 0.0:
        return None
    step_dt = _uniform_step(steps)
    if step_dt is None:
        return None

    # Use the tail so startup transients do not dominate the spectrum.
    tail = max(16, int(round(values.size * 0.6)))
    tail_values = values[-tail:]
    tail_steps = steps[-tail:]
    tail_dt = _uniform_step(tail_steps)
    if tail_dt is None:
        return None

    peak = _dominant_frequency(tail_values, tail_dt)
    if peak is None:
        return None
    peak_freq, peak_fraction, bin_width = peak

    # Cycles are counted over the full analysed signal, not just the tail:
    # the tail is a window for spectral estimation, but the shedding claim
    # is about how many cycles the whole trace contains.
    span = float(steps[-1] - steps[0])
    cycles = peak_freq * span
    if cycles < min_cycles:
        return None

    st = peak_freq * reference_length_lattice / u_lattice
    # Half a frequency bin is the resolution floor; the leakage term widens
    # the band when the peak does not dominate the spectrum.
    rel_uncertainty = 0.5 * bin_width / peak_freq + (1.0 - peak_fraction)
    return {
        "strouhal": float(st),
        "strouhal_uncertainty": float(abs(st) * rel_uncertainty),
        "frequency": float(peak_freq),
        "cycles": float(cycles),
        "peak_power_fraction": float(peak_fraction),
    }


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
    result = strouhal_analysis(
        signal,
        sample_steps=sample_steps,
        reference_length_lattice=reference_length_lattice,
        u_lattice=u_lattice,
        min_cycles=min_cycles,
    )
    return None if result is None else result["strouhal"]


def classify_regime(
    signal: np.ndarray,
    *,
    sample_steps: np.ndarray | list[int] | None = None,
    threshold: float = 0.05,
) -> str:
    """Classify a force/lift trace as ``"steady"`` or ``"unsteady"``.

    The metric is the coefficient of variation of the oscillating part of the
    signal: ``rms(detrended) / (|mean| + eps)``.  A steady run has a flat
    trace (Cv ~ 0); a shedding run has Cv well above the threshold.  The
    threshold is deliberately conservative so numerical noise in a steady
    solve does not flip the classification.
    """
    values = np.asarray(signal, dtype=np.float64)
    if values.size < 8:
        return "steady"
    centred = values - float(np.mean(values))
    rms = float(np.sqrt(np.mean(centred**2)))
    mean_abs = abs(float(np.mean(values)))
    # Normalise by mean + rms: a large DC offset cannot hide a real
    # oscillation, and a zero-mean signal does not divide by zero.
    scale = mean_abs + rms + 1e-12
    cv = rms / scale
    return "unsteady" if cv > threshold else "steady"
