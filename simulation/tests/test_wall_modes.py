"""Wall-mode precedence on links that violate two faces at once.

A population arriving at a grid corner/edge can cross two boundary faces in
one step.  The documented order is ``moving > no_slip > free_slip``
(see ``sstream.lbm.WALL_MODE_CODES``); these tests pin what that means in
practice.

Two facts make the tests precise:

* With ``tau`` very large the BGK collision is nearly the identity
  (``f_out = f - (f - feq)/tau``), so ``solver.f`` after one step reads back
  the streamed populations ``fl`` almost directly.
* A D3Q19 corner link has exactly two nonzero direction components, so a
  double specular reflection equals the full reversal ``opposite[i]`` — the
  same value bounce-back produces.  The only corner link whose treatment
  actually differs between modes is one where ``moving`` injects wall
  momentum, which requires ``c_x != 0`` (an x-face corner).
"""

import numpy as np
import pytest

from sstream.lattice import CS2, WEIGHTS
from sstream.lbm import LbmConfig, LbmSolver, pick_device

DEVICE = pick_device()
U = 0.05
TAU = 1000.0  # collision ~ identity: f after one step ~= streamed populations


def _solver(wall_modes: dict[str, str], moving_wall_speed: float = 0.0) -> LbmSolver:
    """No inlet: every face is a wall, so x/y/z corners are all reachable."""
    config = LbmConfig(
        shape=(12, 10, 10),
        tau=TAU,
        smagorinsky=0.0,
        periodic=(False, False, False),
        inlet_speed=0.0,
        wall_modes=wall_modes,
        moving_wall_speed=moving_wall_speed,
        device=DEVICE,
    )
    solver = LbmSolver(config)
    solver.initialize(ux=U)
    solver.step()
    return solver


def test_yz_corner_link_is_identical_for_every_mode_mix():
    """Direction 13 = (0,1,1) lands on cell (x,0,0) from outside y0 *and* z0.

    Bounce-back, composed specular reflection, and the moving branch all
    reduce to the same link reversal here (the moving correction is zero
    because c_x = 0), so the streamed population must not depend on the mode
    mix at all.
    """
    mixes = [
        {"y0": "no_slip", "z0": "free_slip"},
        {"y0": "free_slip", "z0": "no_slip"},
        {"y0": "no_slip", "z0": "no_slip"},
        {"y0": "free_slip", "z0": "free_slip"},
        {"y0": "moving", "z0": "no_slip"},
    ]
    values = []
    for mix in mixes:
        wall_modes = {
            "x0": "free_slip", "x1": "free_slip",
            "y1": "free_slip", "z1": "free_slip",
            **mix,
        }
        solver = _solver(wall_modes, moving_wall_speed=U)
        values.append(float(solver.f.numpy()[13, 6, 0, 0]))
    for value in values[1:]:
        assert value == pytest.approx(values[0], abs=2e-5)


def test_moving_wall_wins_over_bounce_back_at_an_xy_corner():
    """Direction 7 = (1,1,0) lands on cell (0,0,z) from outside x0 *and* y0.

    With ``x0="moving"`` the link gets bounce-back plus the wall-momentum
    injection even though ``y0="no_slip"`` also demands a bounce: moving wins.
    With ``x0="free_slip"``/``"no_slip"`` and a no-slip y0 the link is a plain
    reversal, identical to full bounce-back.
    """
    z = 5
    base = _solver({"x0": "no_slip", "y0": "no_slip"}, moving_wall_speed=U)
    slip = _solver({"x0": "free_slip", "y0": "no_slip"}, moving_wall_speed=U)
    moving = _solver({"x0": "moving", "y0": "no_slip"}, moving_wall_speed=U)
    moving_slip = _solver({"x0": "moving", "y0": "free_slip"}, moving_wall_speed=U)

    f_base = float(base.f.numpy()[7, 0, 0, z])
    f_slip = float(slip.f.numpy()[7, 0, 0, z])
    f_moving = float(moving.f.numpy()[7, 0, 0, z])
    f_moving_slip = float(moving_slip.f.numpy()[7, 0, 0, z])

    # no_slip on either face forces the plain reversal; free_slip on x0 does
    # not change that while y0 stays no-slip.
    assert f_slip == pytest.approx(f_base, abs=2e-5)

    # The moving branch adds 2 * w_i * rho * (c_i . u_wall) / cs2 with
    # c_i = (1,1,0), u_wall = (U,0,0), rho = 1 from the equilibrium start.
    injection = 2.0 * float(WEIGHTS[7]) * U / CS2
    assert f_moving == pytest.approx(f_base + injection, abs=2e-4)
    # ...and it wins over a free-slip partner face as well.
    assert f_moving_slip == pytest.approx(f_moving, abs=2e-4)
