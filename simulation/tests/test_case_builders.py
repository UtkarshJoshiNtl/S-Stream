"""Case builders must describe the boundaries they claim to."""

from __future__ import annotations

import numpy as np
import pytest
from sstream.flowframe import FlowFrame
from sstream.run import channel, porous
from sstream.spec import Inlet, Outlet, Periodic, Wall, random_porous_mask


@pytest.mark.cpu
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_channel_puts_inlet_and_outlet_on_the_requested_axis(axis: str) -> None:
    domain = channel(flow_axis=axis)
    assert isinstance(domain.boundaries[f"{axis}min"], Inlet)
    assert isinstance(domain.boundaries[f"{axis}max"], Outlet)
    frame = FlowFrame.from_domain(domain)
    assert frame.axis == "xyz".index(axis)
    assert frame.direction == 1


@pytest.mark.cpu
def test_channel_plates_toggle_the_side_walls() -> None:
    duct = channel(flow_axis="x", plates=True)
    open_channel = channel(flow_axis="x", plates=False)
    for face in ("ymin", "ymax", "zmin", "zmax"):
        assert isinstance(duct.boundaries[face], Wall)
        assert duct.boundaries[face].kind == "no_slip"
        assert isinstance(open_channel.boundaries[face], Wall)
        assert open_channel.boundaries[face].kind == "free_slip"


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("axis", "periodic"),
    [("x", ("y", "z")), ("y", ("x", "z")), ("z", ("x", "y"))],
)
def test_porous_uses_periodic_cross_stream_boundaries(axis: str, periodic: tuple[str, str]) -> None:
    domain = porous(flow_axis=axis)
    for name in periodic:
        assert isinstance(domain.boundaries[f"{name}min"], Periodic)
        assert isinstance(domain.boundaries[f"{name}max"], Periodic)
    frame = FlowFrame.from_domain(domain)
    assert frame.axis == "xyz".index(axis)


@pytest.mark.cpu
def test_random_porous_mask_keeps_inlet_outlet_clear_and_hits_porosity() -> None:
    mask = random_porous_mask((48, 24, 24), radius=2.0, porosity=0.7, seed=3, flow_axis=0)
    assert mask.shape == (48, 24, 24)
    # The inlet/outlet planes are clear so the BCs are not blocked.
    assert not mask[0].any()
    assert not mask[-1].any()
    fluid_fraction = 1.0 - mask.mean()
    assert fluid_fraction == pytest.approx(0.7, abs=0.02)


@pytest.mark.cpu
def test_random_porous_mask_is_deterministic() -> None:
    a = random_porous_mask((40, 20, 20), radius=2.0, porosity=0.65, seed=11)
    b = random_porous_mask((40, 20, 20), radius=2.0, porosity=0.65, seed=11)
    assert np.array_equal(a, b)
