from __future__ import annotations

import numpy as np
import pytest
from sstream.fields import frontal_area
from sstream.flowframe import FlowFrame, parse_flow_axis
from sstream.general import _detect_flow_axis
from sstream.spec import (
    BodyForce,
    Box,
    Domain,
    Inlet,
    Outlet,
    Periodic,
    Wall,
)


def _periodic(axis: str) -> dict[str, Periodic]:
    return {f"{axis}min": Periodic(), f"{axis}max": Periodic()}


@pytest.mark.cpu
def test_detect_flow_axis_x() -> None:
    domain = Domain(
        shape=Box(length=1.0, width=0.1, height=0.1, cells_streamwise=16),
        boundaries={
            "xmin": Inlet.into("xmin", 0.05),
            "xmax": Outlet(),
            **_periodic("y"),
            **_periodic("z"),
        },
    )
    assert _detect_flow_axis(domain) == (0, 1)


@pytest.mark.cpu
def test_detect_flow_axis_negative_y() -> None:
    domain = Domain(
        shape=Box(length=0.1, width=1.0, height=0.1, cells_streamwise=16),
        boundaries={
            "ymax": Inlet.into("ymax", 0.05),
            "ymin": Outlet(),
            **_periodic("x"),
            **_periodic("z"),
        },
    )
    assert _detect_flow_axis(domain) == (1, -1)


@pytest.mark.cpu
def test_frontal_area_axis_selection() -> None:
    solid = np.zeros((4, 3, 2), dtype=bool)
    solid[1, 0, 0] = True  # occupies 1 y-z column when viewed along x
    solid[2, 0, 0] = True  # same y-z column, different x
    solid[2, 2, 1] = True  # another y-z column
    # viewed along x (axis 0): silhouette in y-z has 2 occupied columns
    assert frontal_area(solid, (0.1, 0.2, 0.3), axis=0) == pytest.approx(2 * 0.2 * 0.3)
    # viewed along y (axis 1): silhouette in x-z has 3 occupied columns
    # (x=1,z=0), (x=2,z=0), (x=2,z=1)
    assert frontal_area(solid, (0.1, 0.2, 0.3), axis=1) == pytest.approx(3 * 0.1 * 0.3)
    # viewed along z (axis 2): silhouette in x-y has 3 occupied columns
    # (x=1,y=0), (x=2,y=0), (x=2,y=2)
    assert frontal_area(solid, (0.1, 0.2, 0.3), axis=2) == pytest.approx(3 * 0.1 * 0.2)


@pytest.mark.cpu
def test_parse_flow_axis_accepts_names_and_indices() -> None:
    assert parse_flow_axis(None) is None
    assert parse_flow_axis("x") == 0
    assert parse_flow_axis("Y") == 1
    assert parse_flow_axis(2) == 2
    with pytest.raises(ValueError):
        parse_flow_axis("w")
    with pytest.raises(ValueError):
        parse_flow_axis(3)


@pytest.mark.cpu
def test_flow_frame_derives_axis_and_direction_from_boundaries() -> None:
    frame = FlowFrame.from_domain(
        Domain(
            shape=Box(length=0.1, width=0.1, height=0.5, cells_streamwise=8),
            boundaries={
                "zmax": Inlet.into("zmax", 0.05),
                "zmin": Outlet(),
                **_periodic("x"),
                **_periodic("y"),
            },
        )
    )
    assert frame.axis == 2
    assert frame.direction == -1
    assert frame.inlet_plane == frame.streamwise_cells - 1
    assert frame.outlet_plane == 0
    assert frame.tangential_axes == (0, 1)
    assert np.array_equal(frame.normal, np.array([0.0, 0.0, -1.0]))


@pytest.mark.cpu
def test_flow_frame_rejects_cross_axis_inlet_outlet_pairs() -> None:
    with pytest.raises(ValueError, match="multiple axes"):
        FlowFrame.from_domain(
            Domain(
                shape=Box(length=0.1, width=0.1, height=0.1, cells_streamwise=8),
                boundaries={
                    "xmin": Inlet.into("xmin", 0.05),
                    "ymax": Outlet(),
                    "zmin": Wall(),
                    "zmax": Wall(),
                    "xmax": Wall(),
                    "ymin": Wall(),
                },
            )
        )


@pytest.mark.cpu
def test_flow_frame_rejects_contradictory_directions() -> None:
    with pytest.raises(ValueError, match="contradictory flow direction"):
        FlowFrame.from_domain(
            Domain(
                shape=Box(length=0.1, width=0.1, height=0.1, cells_streamwise=8),
                boundaries={
                    "xmin": Inlet.into("xmin", 0.05),
                    "xmax": Inlet.into("xmax", 0.05),
                    **_periodic("y"),
                    **_periodic("z"),
                },
            )
        )


@pytest.mark.cpu
def test_flow_frame_rejects_angled_inlets() -> None:
    with pytest.raises(ValueError, match="axis-aligned"):
        FlowFrame.from_domain(
            Domain(
                shape=Box(length=0.1, width=0.1, height=0.1, cells_streamwise=8),
                boundaries={
                    "xmin": Inlet((0.05, 0.01, 0.0)),
                    "xmax": Outlet(),
                    **_periodic("y"),
                    **_periodic("z"),
                },
            )
        )


@pytest.mark.cpu
def test_flow_frame_uses_body_force_when_no_inlets_exist() -> None:
    frame = FlowFrame.from_domain(
        Domain(
            shape=Box(length=0.1, width=0.1, height=0.1, cells_streamwise=8),
            boundaries={},
            driving=BodyForce(fx=0.0, fy=-2e-6, fz=0.0),
        )
    )
    assert (frame.axis, frame.direction) == (1, -1)


@pytest.mark.cpu
def test_flow_frame_rejects_domains_with_no_direction_information() -> None:
    with pytest.raises(ValueError, match="cannot determine the flow direction"):
        FlowFrame.from_domain(
            Domain(
                shape=Box(length=0.1, width=0.1, height=0.1, cells_streamwise=8),
                boundaries={},
            )
        )


@pytest.mark.cpu
def test_flow_frame_projects_force_along_its_axes() -> None:
    x_frame = FlowFrame.from_axis(0, 1, (8, 6, 4), (0.1, 0.1, 0.1))
    assert x_frame.project((1.0, 2.0, 3.0)) == (1.0, 2.0, 3.0)

    neg_y_frame = FlowFrame.from_axis(1, -1, (8, 6, 4), (0.1, 0.1, 0.1))
    # Flow travels -y, so drag is -Fy; lift is the first transverse axis (x),
    # lateral the second (z).
    assert neg_y_frame.project((1.0, 2.0, 3.0)) == (-2.0, 1.0, 3.0)


@pytest.mark.cpu
def test_flow_frame_reference_area_matches_flow_axis() -> None:
    solid = np.zeros((6, 5, 4), dtype=bool)
    solid[1:3, 2, 1] = True
    solid[4, 0, 3] = True
    for axis in (0, 1, 2):
        frame = FlowFrame.from_axis(axis, 1, solid.shape, (0.1, 0.2, 0.3))
        assert frame.reference_area(solid) == pytest.approx(
            frontal_area(solid, (0.1, 0.2, 0.3), axis=axis)
        )


@pytest.mark.cpu
def test_flow_frame_probe_plane_sits_upstream_for_both_directions() -> None:
    solid = np.zeros((20, 8, 8), dtype=bool)
    solid[10:14, 3:5, 3:5] = True

    forward = FlowFrame.from_axis(0, 1, solid.shape, (1.0, 1.0, 1.0))
    rearward = FlowFrame.from_axis(0, -1, solid.shape, (1.0, 1.0, 1.0))
    assert forward.probe_plane(solid, upstream_body_lengths=1.0) < 10
    assert rearward.probe_plane(solid, upstream_body_lengths=1.0) > 14


@pytest.mark.cpu
def test_flow_frame_streamwise_length_uses_the_flow_axis() -> None:
    shape = (8, 20, 4)
    frame = FlowFrame.from_axis(1, 1, shape, (0.1, 0.25, 0.5))
    assert frame.streamwise_cells == 20
    assert frame.streamwise_length == pytest.approx(20 * 0.25)


@pytest.mark.cpu
@pytest.mark.metamorphic
def test_flow_frame_force_projection_is_rotation_invariant() -> None:
    """Rotating the grid and force together leaves Cd/Cl unchanged."""
    shape = (16, 12, 8)
    spacing = (0.1, 0.1, 0.1)
    force = np.array([1.7, -0.4, 0.25])
    base = FlowFrame.from_axis(0, 1, shape, spacing)
    base_projection = base.project(force)

    # 90 degrees about z: x -> y, y -> -x, z -> z.
    rotated_shape = (shape[1], shape[0], shape[2])
    rotated_force = np.array([-force[1], force[0], force[2]])
    rotated = FlowFrame.from_axis(1, 1, rotated_shape, spacing)
    rotated_projection = rotated.project(rotated_force)
    # Drag is direction-sensitive; the transverse axes are a basis choice, so
    # compare magnitudes (the physical transverse force is the same vector).
    assert rotated_projection[0] == pytest.approx(base_projection[0])
    assert abs(rotated_projection[1]) == pytest.approx(abs(base_projection[1]))
    assert abs(rotated_projection[2]) == pytest.approx(abs(base_projection[2]))


@pytest.mark.cpu
@pytest.mark.metamorphic
def test_flow_frame_force_projection_is_reflection_invariant() -> None:
    """Reflecting the grid and reversing the flow leaves the drag magnitude."""
    shape = (16, 12, 8)
    spacing = (0.1, 0.1, 0.1)
    force = np.array([1.7, -0.4, 0.25])
    base = FlowFrame.from_axis(0, 1, shape, spacing)

    # Mirror x and reverse the flow: the physical drag magnitude is unchanged.
    mirrored = FlowFrame.from_axis(0, -1, shape, spacing)
    assert mirrored.drag(force * np.array([-1.0, 1.0, 1.0])) == pytest.approx(base.drag(force))
