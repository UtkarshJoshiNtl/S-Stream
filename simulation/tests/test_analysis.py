"""Pure analysis helpers: Strouhal extraction must use the oscillating signal."""

from __future__ import annotations

import numpy as np
import pytest
from sstream.fields import strouhal_number


@pytest.mark.cpu
def test_strouhal_detects_a_clean_sine() -> None:
    # Signal: sin(2*pi*f*t) sampled every 10 lattice steps.
    sample_steps = np.arange(0, 20000, 10)
    f_lattice = 0.001  # cycles per lattice step
    signal = np.sin(2.0 * np.pi * f_lattice * sample_steps)
    st = strouhal_number(
        signal,
        sample_steps=sample_steps,
        reference_length_lattice=10.0,
        u_lattice=0.05,
    )
    # St = f * D / U = 0.001 * 10 / 0.05 = 0.2
    assert st == pytest.approx(0.2, rel=0.02)


@pytest.mark.cpu
def test_strouhal_ignores_constant_signal() -> None:
    sample_steps = np.arange(0, 5000, 10)
    signal = np.ones_like(sample_steps, dtype=float)
    assert (
        strouhal_number(
            signal,
            sample_steps=sample_steps,
            reference_length_lattice=10.0,
            u_lattice=0.05,
        )
        is None
    )


@pytest.mark.cpu
def test_strouhal_uses_lift_not_drag_for_symmetric_shedding() -> None:
    sample_steps = np.arange(0, 20000, 10)
    f_lift = 0.001
    lift = 0.1 * np.sin(2.0 * np.pi * f_lift * sample_steps)
    # Drag oscillates at twice the shedding frequency in a symmetric wake.
    drag = 1.0 + 0.02 * np.cos(2.0 * np.pi * 2.0 * f_lift * sample_steps)
    st_lift = strouhal_number(
        lift, sample_steps=sample_steps, reference_length_lattice=10.0, u_lattice=0.05
    )
    st_drag = strouhal_number(
        drag, sample_steps=sample_steps, reference_length_lattice=10.0, u_lattice=0.05
    )
    assert st_lift == pytest.approx(0.2, rel=0.02)
    assert st_drag == pytest.approx(0.4, rel=0.02)  # proves drag gives the wrong number
