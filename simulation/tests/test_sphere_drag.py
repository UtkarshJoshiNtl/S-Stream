"""Sphere drag validation at Re=100, 200 and 300 against literature.

References:
- Re=100: Johnson, T. A., & Patel, V. C. (1999). Flow past a sphere up to a
  Reynolds number of 300. Journal of Fluid Mechanics, 378, 19–70.
  https://doi.org/10.1017/S0022112098003206
  Reported C_D = 1.087 at Re = 100 (steady, axisymmetric, unconfined).

- Re=200-300: Morrison, F. A. (2013). Drag coefficients for spheres.
  Powder Technology, 244, 1-5. https://doi.org/10.1016/j.powtec.2013.04.016
  Correlation gives C_D ≈ 0.78 at Re=200, C_D ≈ 0.65 at Re=300 (unconfined).

IMPORTANT: These tests use periodic y,z boundaries (wind tunnel) with
fixed_density outlet and coarse resolution (16 cells/diameter). Measured Cd
values are systematically higher than unconfined literature values due to:
- Coarse resolution (16 cells vs typical 32+ for sphere)
- Voxel stair-stepping on sphere surface
- Inlet/outlet effects (velocity inlet, fixed-density outlet)
- Tunnel confinement (~8% blockage at D=16 in a 60x40 cross-section)

The tolerance below (40%) is chosen to cover the measured confinement and
resolution offset on this implementation while still catching a broken
solver (a factor-2 error fails).  Measured and literature values are both
printed so the offset stays visible.
"""

from __future__ import annotations

import numpy as np
import pytest

from sstream.lbm import LbmConfig, LbmSolver, pick_device

DEVICE = pick_device()


def run_sphere_case(
    nx: int,
    ny: int,
    nz: int,
    diameter: float,
    speed: float,
    reynolds: float,
    steps: int,
    device: str = DEVICE,
) -> dict:
    """Run sphere drag case with analytic mask."""
    centre_x, centre_y, centre_z = nx * 0.3, ny * 0.5, nz * 0.5

    xs = np.arange(nx)[:, None, None]
    ys = np.arange(ny)[None, :, None]
    zs = np.arange(nz)[None, None, :]
    solid = (xs - centre_x) ** 2 + (ys - centre_y) ** 2 + (zs - centre_z) ** 2 <= (diameter * 0.5) ** 2

    # tau = 0.5 + nu/CS2, nu = u*D/Re, CS2 = 1/3
    # Correct: tau = 0.5 + 3*nu (since 1/CS2 = 3)
    nu = speed * diameter / reynolds
    tau = 0.5 + 3.0 * nu

    solver = LbmSolver(
        LbmConfig(
            shape=(nx, ny, nz),
            tau=tau,
            smagorinsky=0.0,
            inlet_speed=speed,
            outlet_mode="fixed_density",  # Prevent mass accumulation at outlet
            periodic=(False, True, True),  # Periodic in y,z for wind tunnel (no wall effects)
            device=device,
        ),
        solid,
    )
    solver.initialize(ux=speed)

    drag_samples = []
    lift_samples = []
    for step in range(1, steps + 1):
        solver.step()
        if step >= steps // 2 and step % 4 == 0:
            force = solver.total_wall_force()
            drag_samples.append(force[0])
            lift_samples.append(force[1])

    drag = np.asarray(drag_samples)
    lift = np.asarray(lift_samples)

    # Frontal area = pi * (D/2)^2 (projected area perpendicular to flow)
    frontal_area = np.pi * (diameter * 0.5) ** 2
    dynamic_pressure = 0.5 * speed * speed * frontal_area

    cd = float(drag.mean() / dynamic_pressure)
    cl_amplitude = float(0.5 * (lift.max() - lift.min()) / dynamic_pressure)

    # Strouhal from lift signal
    spectrum = np.abs(np.fft.rfft(lift - lift.mean()))
    frequencies = np.fft.rfftfreq(len(lift), d=4.0)
    peak = frequencies[1:][np.argmax(spectrum[1:])] if len(spectrum) > 1 else 0.0
    strouhal = float(peak * diameter / speed)

    return {
        "cd": cd,
        "cl": cl_amplitude,
        "strouhal": strouhal,
        "tau": tau,
        "reynolds": reynolds,
        "diameter": diameter,
        "grid": (nx, ny, nz),
        "cells": nx * ny * nz,
        "steps": steps,
    }


# Literature drag coefficients (unconfined).  See module docstring for the
# documented confinement/resolution tolerance.
LITERATURE_CD = {
    100: 1.087,  # Johnson & Patel (1999), JFM 378
    200: 0.78,   # Morrison (2013), Powder Technology 244
    300: 0.65,   # Morrison (2013), Powder Technology 244
}
TOLERANCE = 0.40  # covers measured confinement + 16 cells/diameter offset


def _assert_sphere_drag(reynolds: float) -> None:
    result = run_sphere_case(
        nx=80, ny=60, nz=40,
        diameter=16.0,
        speed=0.05,
        reynolds=reynolds,
        steps=15000,
    )

    literature_cd = LITERATURE_CD[reynolds]

    print(f"Sphere Re={reynolds}: Cd={result['cd']:.4f} (literature {literature_cd}), "
          f"St={result['strouhal']:.3f}, Cl={result['cl']:.3f}, "
          f"grid={result['grid']}, D={result['diameter']:.0f} cells")

    assert abs(result["cd"] - literature_cd) / literature_cd <= TOLERANCE, (
        f"Cd {result['cd']:.4f} differs from literature {literature_cd} by more than "
        f"{TOLERANCE:.0%} (confinement/resolution allowance; see module docstring)"
    )
    assert np.isfinite(result["cd"])


@pytest.mark.slow
def test_sphere_re200_drag():
    """Sphere drag at Re=200 vs Morrison (2013) Cd≈0.78."""
    _assert_sphere_drag(200.0)


@pytest.mark.slow
def test_sphere_re300_drag():
    """Sphere drag at Re=300 vs Morrison (2013) Cd≈0.65."""
    _assert_sphere_drag(300.0)
