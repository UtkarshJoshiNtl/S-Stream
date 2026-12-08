"""Boundary-condition matrix: every face, axis, edge, and outlet mode.

Phase 4 trusts the boundary treatment, so these tests pin it directly rather
than only through a validation case:

* an inlet/outlet pair on each of the three axes holds a uniform stream;
* the inlet velocity *vector* is used, not just an x speed;
* both outlet modes (zero-gradient and fixed-density) are exercised;
* free-slip and no-slip behave differently on both transverse axes;
* a moving wall drives the fluid;
* edge/corner precedence is explicit: a wall wins over an inlet, and the
  earlier face wins between two inlets;
* solids floating in the cross-section on an inlet/outlet plane are refused.
"""

from __future__ import annotations

import numpy as np
import pytest
from sstream.lattice import CS2, DIRECTIONS
from sstream.lbm import (
    BC_INLET,
    BC_OUTLET_FIXED_DENSITY,
    BC_OUTLET_ZERO_GRADIENT,
    BC_WALL_FREESLIP,
    BC_WALL_MOVING,
    BC_WALL_NOSLIP,
    FaceBC,
    LbmConfig,
    LbmSolver,
    pick_device,
)

DEVICE = pick_device()

FACE_NAMES = ("x0", "x1", "y0", "y1", "z0", "z1")


def _pop_velocity(solver: LbmSolver) -> np.ndarray:
    """Velocity from the live populations, including the boundary writes.

    ``solver.velocity()`` returns the field the *streaming* kernel cached, which
    is computed before the inlet/outlet kernel overwrites the face.  To see the
    applied boundary condition (and therefore to test corner precedence) we
    must rebuild the moments from ``solver.f`` instead.
    """
    f = solver.f.numpy().astype(np.float64)
    dirs = np.asarray(DIRECTIONS, dtype=np.float64)
    rho = f.sum(axis=0)
    u = np.empty(f.shape[1:] + (3,), dtype=np.float64)
    for axis in range(3):
        u[..., axis] = np.einsum("i,ixyz->xyz", dirs[:, axis], f) / rho
    return u


def _box(axis: int, length: int = 24, width: int = 12, *, u: float):
    """Shape/periodic/inlet-outlet setup for flow along ``axis``."""
    shape = [width, width, width]
    shape[axis] = length
    periodic = [True, True, True]
    periodic[axis] = False
    low, high = FACE_NAMES[2 * axis], FACE_NAMES[2 * axis + 1]
    velocity = [0.0, 0.0, 0.0]
    velocity[axis] = u
    boundaries = {
        low: FaceBC(BC_INLET, tuple(velocity)),
        high: FaceBC(BC_OUTLET_FIXED_DENSITY),
    }
    init = [0.0, 0.0, 0.0]
    init[axis] = u
    return shape, tuple(periodic), boundaries, tuple(init)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_inlet_outlet_holds_a_uniform_stream_on_each_axis(axis: int) -> None:
    u = 0.02
    shape, periodic, boundaries, init = _box(axis, u=u)
    solver = LbmSolver(
        LbmConfig(shape=shape, tau=0.7, periodic=periodic, boundaries=boundaries, device=DEVICE)
    )
    solver.initialize(*init)
    solver.run(150)

    plane = shape[axis] // 2
    slab = np.take(solver.velocity(), plane, axis=axis)
    # The streamwise component follows the inlet; the transverse ones are zero.
    assert float(slab[..., axis].mean()) == pytest.approx(u, rel=0.02)
    for other in range(3):
        if other != axis:
            assert float(np.abs(slab[..., other]).max()) < 1e-4


def test_inlet_uses_the_full_velocity_vector() -> None:
    u = np.array([0.012, 0.008, 0.0])
    solver = LbmSolver(
        LbmConfig(
            shape=(24, 16, 16),
            tau=0.7,
            periodic=(False, True, True),
            boundaries={
                "x0": FaceBC(BC_INLET, tuple(u)),
                "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
            },
            device=DEVICE,
        )
    )
    solver.initialize(*u)
    solver.run(150)
    core = solver.velocity()[8:-8, 4:-4, 4:-4]
    assert float(core[..., 0].mean()) == pytest.approx(u[0], rel=0.02)
    assert float(core[..., 1].mean()) == pytest.approx(u[1], rel=0.03)


@pytest.mark.parametrize(
    "outlet_kind",
    [BC_OUTLET_ZERO_GRADIENT, BC_OUTLET_FIXED_DENSITY],
    ids=["zero_gradient", "fixed_density"],
)
def test_both_outlet_modes_hold_a_uniform_stream(outlet_kind: int) -> None:
    u = 0.02
    solver = LbmSolver(
        LbmConfig(
            shape=(24, 12, 12),
            tau=0.7,
            periodic=(False, True, True),
            boundaries={
                "x0": FaceBC(BC_INLET, (u, 0.0, 0.0)),
                "x1": FaceBC(outlet_kind),
            },
            device=DEVICE,
        )
    )
    solver.initialize(u, 0.0, 0.0)
    solver.run(200)
    core = solver.velocity()[6:-6, :, :, 0]
    assert float(core.mean()) == pytest.approx(u, rel=0.02)
    assert np.isfinite(solver.density()).all()


@pytest.mark.parametrize("wall_axis", [1, 2], ids=["y_walls", "z_walls"])
def test_free_slip_preserves_tangential_flow_no_slip_damps_it(wall_axis: int) -> None:
    """A shear-free stream is invisible to free-slip but damped by no-slip."""
    shape = [10, 10, 10]
    periodic = [True, True, True]
    periodic[wall_axis] = False
    tangential = [0.0, 0.0, 0.0]
    for other in range(3):
        if other != wall_axis:
            tangential[other] = 0.02
    low, high = FACE_NAMES[2 * wall_axis], FACE_NAMES[2 * wall_axis + 1]

    def run(mode: int):
        solver = LbmSolver(
            LbmConfig(
                shape=tuple(shape),
                tau=0.6,
                periodic=tuple(periodic),
                boundaries={low: FaceBC(mode), high: FaceBC(mode)},
                device=DEVICE,
            )
        )
        solver.initialize(*tangential)
        solver.run(300)
        return solver.velocity()

    free = run(BC_WALL_FREESLIP)
    for other in range(3):
        if other != wall_axis:
            assert np.allclose(free[..., other], tangential[other], atol=1e-4)

    damped = run(BC_WALL_NOSLIP)
    wall_slice = [slice(None)] * 3
    wall_slice[wall_axis] = 0
    wall_slice = tuple(wall_slice)
    tangential_speed = sum(
        np.abs(damped[wall_slice][..., other]).mean()
        for other in range(3)
        if other != wall_axis
    )
    assert tangential_speed < 0.02 * 0.5


def test_moving_wall_drives_the_fluid() -> None:
    """The top wall moves in +x and drags the adjacent fluid with it."""
    u_wall = 0.05
    solver = LbmSolver(
        LbmConfig(
            shape=(12, 12, 12),
            tau=0.7,
            periodic=(True, False, True),
            boundaries={
                "y0": FaceBC(BC_WALL_NOSLIP),
                "y1": FaceBC(BC_WALL_MOVING, (u_wall, 0.0, 0.0)),
            },
            device=DEVICE,
        )
    )
    solver.initialize()
    solver.run(4000)
    velocity = solver.velocity()
    # The fluid next to the moving wall is dragged along; the bulk has the
    # same sign of velocity because this is Couette flow.
    near_wall = float(velocity[:, -2, :, 0].mean())
    bulk = float(velocity[:, 6, :, 0].mean())
    assert near_wall > 0.4 * u_wall
    assert 0.0 < bulk < near_wall


def test_wall_wins_over_inlet_at_a_shared_edge() -> None:
    """At the inlet/no-slip-wall corner the wall, not the inlet, sets the cell."""
    u = 0.02
    solver = LbmSolver(
        LbmConfig(
            shape=(24, 16, 8),
            tau=0.7,
            periodic=(False, False, True),
            boundaries={
                "x0": FaceBC(BC_INLET, (u, 0.0, 0.0)),
                "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
                "y0": FaceBC(BC_WALL_NOSLIP),
                "y1": FaceBC(BC_WALL_NOSLIP),
            },
            device=DEVICE,
        )
    )
    solver.initialize(u, 0.0, 0.0)
    solver.run(200)
    velocity = _pop_velocity(solver)
    edge = float(abs(velocity[0, 0, 4, 0]))
    interior = float(velocity[0, 8, 4, 0])
    # The inlet drives the interior face cell, but the wall corner stays slow.
    assert interior == pytest.approx(u, rel=0.05)
    assert edge < 0.5 * u


def test_earlier_inlet_wins_a_shared_edge() -> None:
    """Two inlets meeting at an edge: the face earlier in WALL_FACES order wins."""
    ux, uy = 0.02, 0.015
    solver = LbmSolver(
        LbmConfig(
            shape=(24, 16, 8),
            tau=0.7,
            periodic=(False, False, True),
            boundaries={
                "x0": FaceBC(BC_INLET, (ux, 0.0, 0.0)),
                "y0": FaceBC(BC_INLET, (0.0, uy, 0.0)),
                "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
                "y1": FaceBC(BC_WALL_NOSLIP),
            },
            device=DEVICE,
        )
    )
    solver.initialize(ux, uy, 0.0)
    solver.run(100)
    velocity = _pop_velocity(solver)
    # On the x0/y0 edge, x0 (earlier) wins, so u_x tracks ux and u_y is tiny.
    assert float(velocity[0, 0, 4, 0]) == pytest.approx(ux, rel=0.15)
    assert abs(float(velocity[0, 0, 4, 1])) < 0.5 * uy


def test_inlet_on_a_periodic_axis_is_rejected() -> None:
    with pytest.raises(ValueError, match="periodic"):
        LbmConfig(
            shape=(12, 12, 12),
            periodic=(True, True, True),
            boundaries={"x0": FaceBC(BC_INLET, (0.02, 0.0, 0.0))},
        )


def test_body_floating_on_an_inlet_plane_is_refused() -> None:
    mask = np.zeros((24, 16, 16), dtype=bool)
    ys = np.arange(16)[:, None]
    zs = np.arange(16)[None, :]
    disc = (ys - 8) ** 2 + (zs - 8) ** 2 <= 9
    mask[0] = disc  # a sphere clipped by the x0 plane
    with pytest.raises(ValueError, match="floating in the cross-section"):
        LbmSolver(
            LbmConfig(
                shape=(24, 16, 16),
                tau=0.7,
                periodic=(False, True, True),
                boundaries={
                    "x0": FaceBC(BC_INLET, (0.02, 0.0, 0.0)),
                    "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
                },
                device=DEVICE,
            ),
            mask,
        )


def test_channel_walls_meeting_an_inlet_plane_are_allowed() -> None:
    """Side walls that run into the inlet/outlet planes are not a clipped body."""
    mask = np.zeros((24, 16, 16), dtype=bool)
    mask[:, 0:2, :] = True
    mask[:, -2:, :] = True
    solver = LbmSolver(
        LbmConfig(
            shape=(24, 16, 16),
            tau=0.7,
            periodic=(False, True, True),
            boundaries={
                "x0": FaceBC(BC_INLET, (0.02, 0.0, 0.0)),
                "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
            },
            device=DEVICE,
        ),
        mask,
    )
    solver.run(20)
    assert solver.fluid_cells > 0


def test_clipped_body_is_allowed_when_explicitly_opted_in() -> None:
    mask = np.zeros((24, 16, 16), dtype=bool)
    ys = np.arange(16)[:, None]
    zs = np.arange(16)[None, :]
    disc = (ys - 8) ** 2 + (zs - 8) ** 2 <= 9
    mask[0] = disc
    solver = LbmSolver(
        LbmConfig(
            shape=(24, 16, 16),
            tau=0.7,
            periodic=(False, True, True),
            boundaries={
                "x0": FaceBC(BC_INLET, (0.02, 0.0, 0.0)),
                "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
            },
            allow_solid_on_boundary=True,
            device=DEVICE,
        ),
        mask,
    )
    solver.run(5)
    assert solver.fluid_cells > 0


def test_poiseuille_wall_force_equals_body_force() -> None:
    """Control-volume momentum balance on a forced channel (independent force)."""
    nx, ny, nz = 4, 20, 4
    solid = np.zeros((nx, ny, nz), dtype=bool)
    solid[:, 0, :] = True
    solid[:, -1, :] = True
    tau = 0.65
    target = 0.04
    nu = CS2 * (tau - 0.5)
    height = ny - 2
    force = 8.0 * nu * target / (height * height)
    solver = LbmSolver(
        LbmConfig(
            shape=(nx, ny, nz),
            tau=tau,
            body_force=(force, 0.0, 0.0),
            periodic=(True, False, True),
            device=DEVICE,
        ),
        solid,
    )
    solver.run(12000)
    expected = force * nx * height * nz
    total = float(solver.total_wall_force_exact()[0])
    assert total == pytest.approx(expected, rel=0.01)
