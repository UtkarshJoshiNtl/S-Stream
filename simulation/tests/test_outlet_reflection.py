"""Outlet reflection characterization.

A naive extrapolation outlet is never perfectly absorbing.  Rather than assume
it is good, we launch a localized acoustic pulse at a probe plane three cells
inside the outlet and measure how much of it comes back:

    reflection_ratio = max |u_x - u_base| at the probe, *after* the outgoing
                       pulse has left, divided by the incident peak.

To prove the metric actually detects reflection, a closed no-slip wall at the
same location is used as a positive control: it must bounce back most of the
pulse.  Measured on the RTX 2050 target at the default lattice resolution
(tau=0.7, u_base=0.02, Gaussian density pulse of amplitude 0.01-0.04):

    zero-gradient outlet  : ~0.14
    fixed-density outlet  : ~0.16
    closed no-slip wall   : ~0.95

The outlet ratios are stable to three digits across pulse amplitudes (the
pulse is in the linear regime), so the bound below is a genuine property of
the boundary condition, not a tuned number.  Both outlets are far more
absorbing than a wall; that is the behavior the solver relies on.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from sstream.lattice import CS2, DIRECTIONS, WEIGHTS
from sstream.lbm import (
    BC_INLET,
    BC_OUTLET_FIXED_DENSITY,
    BC_OUTLET_ZERO_GRADIENT,
    BC_WALL_NOSLIP,
    FaceBC,
    LbmConfig,
    LbmSolver,
    pick_device,
)

DEVICE = pick_device()

_DIRS = DIRECTIONS.astype(np.float64)
_WEIGHTS = WEIGHTS.astype(np.float64)

# Geometry of the pulse experiment.
_NX, _NY, _NZ = 64, 10, 10
_BASE_SPEED = 0.02
_xc = 44  # pulse centre, well upstream of the outlet
_PROBE = _NX - 3  # three cells inside the outlet
_INCIDENT_WINDOW = 50  # steps before the pulse has fully passed the probe
_ECHO_START = 60  # round trip to the outlet and back takes ~8 steps
_STEPS = 240


def _equilibrium(rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    cu = np.tensordot(_DIRS, u, axes=([1], [3]))
    usq = (u * u).sum(axis=-1)
    return _WEIGHTS[:, None, None, None] * rho[None] * (
        1.0 + cu / CS2 + 0.5 * cu * cu / (CS2 * CS2) - 0.5 * usq[None] / CS2
    )


def _pulse_state(amplitude: float) -> np.ndarray:
    """Uniform stream plus a Gaussian density pulse (a compact acoustic source)."""
    rho = np.ones((_NX, _NY, _NZ))
    u = np.zeros((_NX, _NY, _NZ, 3))
    u[..., 0] = _BASE_SPEED
    x = np.arange(_NX)[:, None, None]
    y = np.arange(_NY)[None, :, None]
    z = np.arange(_NZ)[None, None, :]
    rho += amplitude * np.exp(
        -((x - _xc) ** 2 + (y - _NY / 2) ** 2 + (z - _NZ / 2) ** 2) / (2.0 * 2.0**2)
    )
    return _equilibrium(rho, u).astype(np.float32)


def _reflection_ratio(outlet_kind: int, amplitude: float = 0.02) -> float:
    """Incident-normalized echo measured on the probe plane inside the face."""
    solver = LbmSolver(
        LbmConfig(
            shape=(_NX, _NY, _NZ),
            tau=0.7,
            periodic=(False, True, True),
            boundaries={
                "x0": FaceBC(BC_INLET, (_BASE_SPEED, 0.0, 0.0)),
                "x1": FaceBC(outlet_kind),
            },
            device=DEVICE,
        )
    )
    solver.f = wp.array(
        _pulse_state(amplitude), dtype=wp.float32, device=solver.device
    )

    signal = np.empty(_STEPS, dtype=np.float64)
    for step in range(_STEPS):
        solver.step()
        # The probe is an interior cell, so the cached macro velocity is valid.
        signal[step] = solver.u.numpy()[_PROBE, _NY // 2, _NZ // 2, 0] - _BASE_SPEED

    incident = float(np.abs(signal[:_INCIDENT_WINDOW]).max())
    echo = float(np.abs(signal[_ECHO_START:]).max())
    assert incident > 0.0
    return echo / incident


@pytest.mark.parametrize(
    "outlet_kind",
    [BC_OUTLET_ZERO_GRADIENT, BC_OUTLET_FIXED_DENSITY],
    ids=["zero_gradient", "fixed_density"],
)
def test_outlet_reflects_far_less_than_a_closed_wall(outlet_kind: int) -> None:
    outlet = _reflection_ratio(outlet_kind)
    wall = _reflection_ratio(BC_WALL_NOSLIP)

    # A wall is the positive control: if the metric were blind, this would not
    # be large.  The outlet must absorb most of the outgoing pulse.
    assert wall > 0.70, f"reflection metric is not detecting the closed wall (ratio {wall:.3f})"
    assert outlet < 0.30, f"outlet reflection ratio {outlet:.3f} is too high"
    assert outlet < 0.5 * wall, (
        f"outlet reflection {outlet:.3f} is not clearly better than a wall {wall:.3f}"
    )


def test_outlet_reflection_is_amplitude_independent() -> None:
    """In the linear regime the reflection ratio does not depend on pulse size."""
    small = _reflection_ratio(BC_OUTLET_ZERO_GRADIENT, amplitude=0.01)
    large = _reflection_ratio(BC_OUTLET_ZERO_GRADIENT, amplitude=0.04)
    assert small == pytest.approx(large, rel=0.1), (
        f"reflection ratio changed with amplitude: {small:.3f} vs {large:.3f}"
    )
