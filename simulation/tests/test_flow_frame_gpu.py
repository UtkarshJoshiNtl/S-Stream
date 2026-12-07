"""GPU checks that the axis-generic reductions are really axis-generic."""

from __future__ import annotations

import pytest
from sstream.general import GeneralPlan, run_general
from sstream.lbm import LbmConfig, LbmSolver, pick_device
from sstream.spec import (
    Box,
    Domain,
    Fluid,
    Inlet,
    Outlet,
    Periodic,
    ProceduralSolid,
)


@pytest.mark.gpu
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_plane_normal_speed_reads_the_flow_axis(axis: int) -> None:
    shape = (8, 10, 12)
    solver = LbmSolver(
        LbmConfig(shape=shape, tau=0.8, periodic=(True, True, True), device=pick_device())
    )
    velocity = [0.0, 0.0, 0.0]
    velocity[axis] = 0.05
    solver.initialize(*velocity)

    plane = shape[axis] // 2
    assert solver.plane_normal_speed(axis, plane, direction=1) == pytest.approx(0.05, rel=1e-5)
    transverse = (axis + 1) % 3
    assert solver.plane_normal_speed(transverse, shape[transverse] // 2) == pytest.approx(
        0.0, abs=1e-6
    )


@pytest.mark.gpu
@pytest.mark.metamorphic
def test_rotated_sphere_case_has_the_same_drag() -> None:
    """The same physical case with x-flow and y-flow gives the same Cd.

    The two grids are exact 90-degree rotations of each other: a 40-cell
    streamwise axis, a 30x30 cross-section, and a sphere at the centre.  The
    drag reduction must follow the flow frame, not a hardcoded axis.
    """
    diameter = 0.006
    tau = 0.8
    speed = 0.002
    u_lattice = 0.05
    fluid = Fluid(speed=speed, kinematic_viscosity=1e-6, reference_length=diameter)

    def run(axis: int):
        if axis == 0:
            box = Box(length=0.04, width=0.03, height=0.03, cells_streamwise=40)
            boundaries = {
                "xmin": Inlet.into("xmin", u_lattice),
                "xmax": Outlet(mode="fixed_density"),
                "ymin": Periodic(),
                "ymax": Periodic(),
                "zmin": Periodic(),
                "zmax": Periodic(),
            }
            centre = (0.02, 0.0, 0.015)
        else:
            box = Box(length=0.03, width=0.04, height=0.03, cells_streamwise=30)
            boundaries = {
                "ymin": Inlet.into("ymin", u_lattice),
                "ymax": Outlet(mode="fixed_density"),
                "xmin": Periodic(),
                "xmax": Periodic(),
                "zmin": Periodic(),
                "zmax": Periodic(),
            }
            centre = (0.015, 0.0, 0.015)

        domain = Domain(
            shape=box,
            boundaries=boundaries,
            solid=ProceduralSolid("sphere", {"center": centre, "radius": diameter / 2}),
        )
        plan = GeneralPlan(
            domain=domain,
            fluid=fluid,
            steps=1000,
            u_lattice=u_lattice,
            tau=tau,
            smagorinsky=0.0,
            dye=False,
        )
        return run_general(plan)

    x_flow = run(0)
    y_flow = run(1)

    assert (x_flow.flow_axis, x_flow.flow_direction) == (0, 1)
    assert (y_flow.flow_axis, y_flow.flow_direction) == (1, 1)
    assert y_flow.reference_area == pytest.approx(x_flow.reference_area)
    assert y_flow.freestream_lattice == pytest.approx(x_flow.freestream_lattice, rel=1e-5)
    assert y_flow.cd == pytest.approx(x_flow.cd, rel=1e-3)
    assert abs(y_flow.cl) < 1e-4
