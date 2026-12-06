"""Gauge-pressure momentum exchange tests.

The momentum-exchange force used to count the full bounce-back population,
so a body touching a wall felt the ambient pressure cs2*rho (~0.33) with no
balancing term from the other side.  The gauge form subtracts the
rest-state equilibrium population ``w_i * rho_ref`` from every link:

    force = -2 * c_i * (f_bounced - w_i * rho_ref)

For a closed body floating in the flow the extra term cancels around the
surface (drag unchanged to floating-point precision); for a body touching a
wall the unbalanced ambient pressure is removed, leaving only the dynamic
contribution.

Tests:
  (i)   a solid block resting on a wall in still fluid at rho=1 gives zero
        force in all components;
  (ii)  a floating sphere in uniform flow keeps the same drag within 1%;
  (iii) a sphere resting on the floor drops from Cz ~ -54 to order 1.
"""

from __future__ import annotations

import numpy as np
import pytest

from sstream.lbm import LbmConfig, LbmSolver, pick_device

DEVICE = pick_device()


def _still_block_force(gauge: bool) -> np.ndarray:
    """Total force on a block resting on the floor of a still fluid."""
    shape = (16, 12, 10)
    solid = np.zeros(shape, dtype=bool)
    solid[4:8, 3:7, 0:2] = True  # block on the floor, merged with the wall
    solver = LbmSolver(
        LbmConfig(
            shape=shape,
            tau=0.6,
            periodic=(False, False, False),
            inlet_speed=0.0,
            wall_modes={"x0": "no_slip", "x1": "no_slip", "y0": "no_slip", "y1": "no_slip", "z0": "no_slip", "z1": "no_slip"},
            gauge_pressure=gauge,
            device=DEVICE,
        ),
        solid,
    )
    solver.initialize(ux=0.0, uy=0.0, uz=0.0)
    solver.run(50)
    return np.asarray(solver.total_wall_force(), dtype=float)


def test_still_block_on_wall_has_zero_gauge_force():
    """(i) still fluid, rho=1: the gauge force on a wall-resting block is zero."""
    force_on = _still_block_force(True)
    # float32 roundoff accumulates to ~1e-6 over 50 steps; the exact-rest
    # identity bounced == w_i holds only in exact arithmetic.
    assert np.allclose(force_on, 0.0, atol=1e-5), f"gauge force is not zero: {force_on}"

    # Non-vacuous check: without the gauge term the ambient pressure imbalance
    # is real and the force must not vanish.
    force_off = _still_block_force(False)
    print(f"still-block force: gauge on={force_on}, gauge off={force_off}")
    assert np.linalg.norm(force_off) > 1e-4, (
        "the block produced no force even without the gauge term; the test geometry "
        "is not exercising the bounce-back force path"
    )


def _sphere_mask(shape: tuple[int, int, int], center: tuple[float, float, float], radius: float) -> np.ndarray:
    """Create a spherical solid mask."""
    x, y, z = np.indices(shape)
    cx, cy, cz = center
    r = radius
    return (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < r ** 2


def _run_sphere(position_z: float, gauge: bool) -> tuple[float, float, float]:
    """Run a sphere case and return (Cd, Cy, Cz) averaged over the late window."""
    shape = (60, 40, 40)
    center = (shape[0] * 0.3, shape[1] * 0.5, position_z)
    radius = 5.0
    solid = _sphere_mask(shape, center, radius)
    
    solver = LbmSolver(
        LbmConfig(
            shape=shape,
            tau=0.6,
            smagorinsky=0.12,
            periodic=(False, False, False),
            inlet_speed=0.05,
            wall_modes={"x0": "no_slip", "x1": "no_slip", "y0": "no_slip", "y1": "no_slip", "z0": "no_slip", "z1": "no_slip"},
            gauge_pressure=gauge,
            device=DEVICE,
        ),
        solid,
    )
    solver.initialize(ux=0.05)
    
    # Run simulation
    steps = 2000
    sample_every = 100
    cds, cys, czs = [], [], []
    area = np.pi * radius ** 2  # projected area
    
    for step in range(1, steps + 1):
        solver.step()
        if step % sample_every == 0 and step > steps // 2:
            force = solver.total_wall_force()
            u = 0.05  # inlet speed
            scale = 2.0 / (u * u * area)
            cds.append(force[0] * scale)
            cys.append(force[1] * scale)
            czs.append(force[2] * scale)
    
    return float(np.mean(cds)), float(np.mean(cys)), float(np.mean(czs))


@pytest.mark.slow
def test_floating_sphere_drag_unchanged_by_gauge():
    """(ii) a floating sphere keeps its drag within 1%."""
    cd_before, _, _ = _run_sphere(position_z=20.0, gauge=False)
    cd_after, _, _ = _run_sphere(position_z=20.0, gauge=True)
    change = abs(cd_after - cd_before) / abs(cd_before)
    print(f"floating sphere Cd: gauge off={cd_before:.4f} on={cd_after:.4f} change={change:.2%}")
    assert change < 0.01, f"gauge changed drag by {change:.2%} (limit 1%)"


@pytest.mark.slow
def test_floor_sphere_cz_is_order_one_with_gauge():
    """(iii) a floor-resting sphere drops from Cz ~ -54 to order 1."""
    _, _, cz_before = _run_sphere(position_z=5.0, gauge=False)
    _, _, cz_after = _run_sphere(position_z=5.0, gauge=True)
    print(f"floor-resting sphere Cz: gauge off={cz_before:.3f} on={cz_after:.3f}")
    # The "before" number must actually show the ambient-pressure artifact, so
    # the test cannot pass vacuously.
    assert abs(cz_before) > 10.0, f"expected the pre-gauge artifact (|Cz|>10), got {cz_before:.3f}"
    assert abs(cz_after) < 5.0, f"gauge Cz={cz_after:.3f} is not order 1"
