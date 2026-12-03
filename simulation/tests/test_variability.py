"""Tests for true boundary-condition variability.

These pin the properties that the old x-tied wind-tunnel solver could not
do: per-face independent inlets/outlets, vector inlet velocities, multiple
inlets on different faces, and moving walls on arbitrary faces.
"""

import numpy as np
import pytest

from sstream.lbm import (
    BC_INLET,
    BC_OUTLET_FIXED_DENSITY,
    BC_WALL_FREESLIP,
    BC_WALL_NOSLIP,
    FaceBC,
    LbmConfig,
    LbmSolver,
    pick_device,
)
from sstream.spec import (
    Box,
    Domain,
    Fluid,
    Inlet,
    Outlet,
    Periodic,
    Wall,
    domain_to_lbm_config,
)
from sstream.run import cavity, channel, run

DEVICE = pick_device()


def _solver(config: LbmConfig, solid=None) -> LbmSolver:
    solver = LbmSolver(config, solid)
    solver.initialize()
    return solver


# ---------------------------------------------------------------------------
# Spec -> config mapping
# ---------------------------------------------------------------------------
def test_spec_faces_map_to_solver_faces():
    box = Box(length=0.1, width=0.05, height=0.02, cells_streamwise=16)
    domain = Domain(
        shape=box,
        boundaries={
            "ymin": Inlet.into("ymin", 0.05),
            "ymax": Outlet(mode="fixed_density"),
            "zmin": Wall(kind="no_slip"),
            "zmax": Wall(kind="no_slip"),
            "xmin": Periodic(),
            "xmax": Periodic(),
        },
    )
    cfg = domain_to_lbm_config(domain, tau=0.8)
    assert cfg.periodic == (True, False, False)
    # y0/y1 are the inlet/outlet; x faces are periodic (wall code irrelevant).
    assert "y0" in cfg._bc_faces and "y1" in cfg._bc_faces
    assert cfg._face_bcs["y0"].kind == BC_INLET
    assert cfg._face_bcs["y0"].velocity == (0.0, 0.05, 0.0)
    assert cfg._face_bcs["y1"].kind == BC_OUTLET_FIXED_DENSITY


def test_inlet_into_points_inward():
    assert Inlet.into("xmin", 0.1).velocity == (0.1, 0.0, 0.0)
    assert Inlet.into("xmax", 0.1).velocity == (-0.1, 0.0, 0.0)
    assert Inlet.into("ymin", 0.1).velocity == (0.0, 0.1, 0.0)
    assert Inlet.into("ymax", 0.1).velocity == (0.0, -0.1, 0.0)
    assert Inlet.into("zmin", 0.1).velocity == (0.0, 0.0, 0.1)
    assert Inlet.into("zmax", 0.1).velocity == (0.0, 0.0, -0.1)


def test_periodic_requires_both_faces():
    box = Box(length=0.1, width=0.05, height=0.02, cells_streamwise=16)
    with pytest.raises(ValueError):
        Domain(shape=box, boundaries={"xmin": Periodic(), "xmax": Wall()})


# ---------------------------------------------------------------------------
# Solver-level variability
# ---------------------------------------------------------------------------
def test_inlet_on_y_axis_drives_y_flow():
    """An inlet on ymin with +y velocity produces +y flow (not +x)."""
    nx, ny, nz = 8, 40, 12
    cfg = LbmConfig(
        shape=(nx, ny, nz),
        tau=0.8,
        periodic=(True, False, False),
        boundaries={
            "y0": FaceBC(BC_INLET, (0.0, 0.04, 0.0)),
            "y1": FaceBC(BC_OUTLET_FIXED_DENSITY),
            "z0": FaceBC(BC_WALL_NOSLIP),
            "z1": FaceBC(BC_WALL_NOSLIP),
        },
        device=DEVICE,
    )
    solver = _solver(cfg)
    solver.run(3000)
    u = solver.velocity()
    # Interior uy should be positive and dominant.
    uy = float(u[nx // 2, ny // 2, nz // 2, 1])
    ux = float(u[nx // 2, ny // 2, nz // 2, 0])
    assert uy > 0.01
    assert abs(ux) < uy  # flow is primarily +y, not +x


def test_vector_inlet_diagonal():
    """A vector inlet velocity produces flow with both prescribed components."""
    nx, ny, nz = 40, 8, 12
    cfg = LbmConfig(
        shape=(nx, ny, nz),
        tau=0.8,
        periodic=(False, True, False),
        boundaries={
            "x0": FaceBC(BC_INLET, (0.04, 0.02, 0.0)),
            "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
            "z0": FaceBC(BC_WALL_NOSLIP),
            "z1": FaceBC(BC_WALL_NOSLIP),
        },
        device=DEVICE,
    )
    solver = _solver(cfg)
    solver.run(3000)
    u = solver.velocity()
    # Measure just downstream of the inlet where the vector is freshest.
    ux = float(u[2, ny // 2, nz // 2, 0])
    uy = float(u[2, ny // 2, nz // 2, 1])
    assert ux > 0.02  # dominant +x component
    assert uy > 0.003  # nonzero +y component from the vector inlet


def test_multiple_inlets_on_different_faces():
    """Two inlets on different faces both inject flow."""
    nx, ny, nz = 8, 30, 30
    cfg = LbmConfig(
        shape=(nx, ny, nz),
        tau=0.8,
        periodic=(False, False, False),
        boundaries={
            "y0": FaceBC(BC_INLET, (0.0, 0.03, 0.0)),
            "x0": FaceBC(BC_INLET, (0.03, 0.0, 0.0)),
            "y1": FaceBC(BC_OUTLET_FIXED_DENSITY),
            "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
            "z0": FaceBC(BC_WALL_NOSLIP),
            "z1": FaceBC(BC_WALL_NOSLIP),
        },
        device=DEVICE,
    )
    solver = _solver(cfg)
    solver.run(2000)
    u = solver.velocity()
    # Both uy and ux should be nonzero in the interior.
    uy = float(u[nx // 2, ny // 2, nz // 2, 1])
    ux = float(u[nx // 2, ny // 2, nz // 2, 0])
    assert uy > 0.005
    assert ux > 0.005


def test_outlet_on_non_x_face():
    """An outlet on zmax (not x) works."""
    nx, ny, nz = 8, 20, 20
    cfg = LbmConfig(
        shape=(nx, ny, nz),
        tau=0.8,
        periodic=(True, True, False),
        boundaries={
            "z0": FaceBC(BC_INLET, (0.0, 0.0, 0.03)),
            "z1": FaceBC(BC_OUTLET_FIXED_DENSITY),
        },
        device=DEVICE,
    )
    solver = _solver(cfg)
    solver.run(2000)
    u = solver.velocity()
    uz = float(u[nx // 2, ny // 2, nz // 2, 2])
    assert uz > 0.005  # +z flow


# ---------------------------------------------------------------------------
# Run-layer case builders
# ---------------------------------------------------------------------------
def test_channel_y_direction_poiseuille():
    """Channel in +y gives a parabolic uy profile across z."""
    fluid = Fluid(speed=0.01, density=1.0, kinematic_viscosity=1e-3, reference_length=0.02)
    domain = channel(length=0.1, width=0.04, height=0.02, cells_streamwise=24, flow_axis="y", speed=0.05)
    res = run(domain, fluid, steps=3000, u_lattice=0.05, device=DEVICE)
    u = res.velocity
    nx, ny, nz = res.shape
    prof = u[nx // 2, ny // 2, :, 1]
    # Parabolic: symmetric, max at centre, lower at walls.
    assert prof[nz // 2] > prof[1]
    assert prof[nz // 2] > prof[0]
    assert abs(prof[1] - prof[-2]) < 0.3 * prof[nz // 2]  # roughly symmetric


def test_cavity_lid_drives_recirculation():
    """A moving lid on zmax drives +x flow at the top and return flow below."""
    fluid = Fluid(speed=0.01, density=1.0, kinematic_viscosity=1e-4, reference_length=0.05)
    domain = cavity(size=0.05, cells_streamwise=24, lid_speed=0.05, lid_face="zmax")
    res = run(domain, fluid, steps=6000, u_lattice=0.05, device=DEVICE)
    u = res.velocity
    nx, ny, nz = res.shape
    ux_top = float(u[nx // 2, ny // 2, nz - 2, 0])
    ux_mid = float(u[nx // 2, ny // 2, nz // 2, 0])
    assert ux_top > 0.005  # lid drives +x at top
    assert ux_mid < 0.0  # return flow in the middle
