"""Tests for the machine-readable validity envelope.

The envelope is the contract that says *where* the solver is trustworthy.  A
threshold that cannot fail is a marketing number, so these tests pin both the
warning and the error branches, the exact-boundary behaviour, and the geometry
helpers that feed the metrics.
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest
from sstream.envelope import (
    DEFAULT_ENVELOPE_PATH,
    ENVELOPE_SCHEMA_VERSION,
    EnvelopeError,
    default_envelope,
    frontal_blockage,
    load_envelope,
    streamwise_clearances,
    summary,
)

INSIDE = {
    "lattice_mach": 0.086,
    "tau_min": 0.65,
    "tau_max": 0.65,
    "density_variation": 0.001,
    "max_lattice_speed": 0.05,
    "cells_per_reference_length": 15.0,
    "blockage": 0.03,
    "upstream_lengths": 4.0,
    "downstream_lengths": 8.0,
    "reynolds": 100.0,
    "smagorinsky": 0.0,
}


def _levels(findings):
    return {finding.metric: finding.level for finding in findings}


def test_packaged_envelope_loads_and_declares_every_metric() -> None:
    envelope = default_envelope()
    assert envelope.source == str(DEFAULT_ENVELOPE_PATH)
    assert set(envelope.metrics) == set(INSIDE)
    assert envelope.metrics["lattice_mach"].direction == "max"
    assert envelope.metrics["cells_per_reference_length"].direction == "min"


def test_schema_version_matches_the_file() -> None:
    data = tomllib.loads(DEFAULT_ENVELOPE_PATH.read_text(encoding="utf-8"))
    assert data["schema_version"] == ENVELOPE_SCHEMA_VERSION


def test_a_typical_low_re_setup_is_inside_the_envelope() -> None:
    assert _levels(default_envelope().check(INSIDE)) == dict.fromkeys(INSIDE, "ok")
    assert default_envelope().worst_level(INSIDE) == "ok"


def test_values_past_the_valid_limit_but_inside_the_hard_limit_warn() -> None:
    values = dict(INSIDE, lattice_mach=0.2)  # valid 0.1, hard 0.3
    findings = default_envelope().check(values)
    assert _levels(findings)["lattice_mach"] == "warning"
    assert default_envelope().worst_level(values) == "warning"


def test_values_past_the_hard_limit_are_errors() -> None:
    values = dict(INSIDE, lattice_mach=0.4)  # past hard 0.3
    assert _levels(default_envelope().check(values))["lattice_mach"] == "error"
    assert default_envelope().worst_level(values) == "error"
    assert default_envelope().errors(values)


def test_min_direction_metrics_warn_below_the_valid_limit() -> None:
    values = dict(INSIDE, cells_per_reference_length=6.0)  # valid 10, hard 4
    assert _levels(default_envelope().check(values))["cells_per_reference_length"] == "warning"
    hard = dict(INSIDE, cells_per_reference_length=2.0)  # below hard 4
    assert _levels(default_envelope().check(hard))["cells_per_reference_length"] == "error"


def test_exact_valid_limit_is_inside() -> None:
    values = dict(INSIDE, lattice_mach=0.1, cells_per_reference_length=10.0)
    levels = _levels(default_envelope().check(values))
    assert levels["lattice_mach"] == "ok"
    assert levels["cells_per_reference_length"] == "ok"


def test_metrics_without_a_hard_limit_can_only_warn() -> None:
    # Smagorinsky has valid=0 and no hard limit; any positive value warns.
    values = dict(INSIDE, smagorinsky=0.05)
    findings = default_envelope().check(values)
    assert _levels(findings)["smagorinsky"] == "warning"
    assert not default_envelope().errors(values)


def test_missing_values_are_skipped_so_preflight_and_report_can_split() -> None:
    preflight = {"lattice_mach": 0.086, "tau_min": 0.65, "tau_max": 0.65}
    findings = default_envelope().check(preflight)
    assert {finding.metric for finding in findings} == set(preflight)


def test_non_finite_value_is_an_error() -> None:
    values = dict(INSIDE, density_variation=math.nan)
    finding = next(f for f in default_envelope().check(values) if f.metric == "density_variation")
    assert finding.level == "error"
    assert "not finite" in finding.message


def test_summary_counts_warnings_and_errors() -> None:
    assert summary([]) == "inside envelope"
    warning = default_envelope().check(dict(INSIDE, lattice_mach=0.2))
    assert summary(warning) == "1 warning(s)"
    error = default_envelope().check(dict(INSIDE, lattice_mach=0.4))
    assert summary(error) == "1 error(s), 0 warning(s)"


def test_serialization_is_machine_readable() -> None:
    payload = default_envelope().as_dict()
    assert payload["schema_version"] == ENVELOPE_SCHEMA_VERSION
    assert payload["metrics"]["lattice_mach"]["valid"] == 0.1
    assert "rationale" in payload["metrics"]["blockage"]


def test_unknown_schema_version_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('schema_version = 999\n[metric.x]\ndirection = "max"\nvalid = 1.0\n')
    with pytest.raises(EnvelopeError, match="schema version"):
        load_envelope(bad)


def test_empty_envelope_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "empty.toml"
    bad.write_text("schema_version = 1\n")
    with pytest.raises(EnvelopeError, match="no \\[metric"):
        load_envelope(bad)


def test_bad_direction_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "dir.toml"
    bad.write_text(
        'schema_version = 1\n[metric.x]\ndirection = "sideways"\nvalid = 1.0\n'
    )
    with pytest.raises(EnvelopeError, match="direction"):
        load_envelope(bad)


# --- geometry helpers ------------------------------------------------------
def test_frontal_blockage_matches_the_widest_cross_section() -> None:
    solid = np.zeros((10, 8, 4), dtype=bool)
    # A 2x4 slab centred on the flow axis blocks a quarter of each plane.
    solid[4:6, 3:5, :] = True
    assert frontal_blockage(solid, axis=0) == pytest.approx(8 / 32)
    # No solid anywhere.
    assert frontal_blockage(np.zeros((3, 3, 3), dtype=bool), axis=0) == 0.0


def test_frontal_blockage_uses_the_most_blocked_plane() -> None:
    solid = np.zeros((6, 10, 10), dtype=bool)
    solid[2, :, :] = True  # one fully blocked plane
    assert frontal_blockage(solid, axis=0) == pytest.approx(1.0)


def test_streamwise_clearances_count_reference_lengths_on_each_direction() -> None:
    solid = np.zeros((100, 4, 4), dtype=bool)
    solid[30:40, 1:3, 1:3] = True  # body spans 10 cells
    # diameter = 5 cells, flow toward +x: 30 cells upstream, 60 downstream.
    upstream, downstream = streamwise_clearances(
        solid, axis=0, direction=1, cells_per_reference_length=5.0
    )
    assert upstream == pytest.approx(6.0)
    assert downstream == pytest.approx(12.0)
    # Reversed flow swaps the two sides.
    upstream, downstream = streamwise_clearances(
        solid, axis=0, direction=-1, cells_per_reference_length=5.0
    )
    assert upstream == pytest.approx(12.0)
    assert downstream == pytest.approx(6.0)


def test_streamwise_clearances_are_none_without_a_body_or_scale() -> None:
    empty = np.zeros((10, 4, 4), dtype=bool)
    assert streamwise_clearances(empty, axis=0, direction=1, cells_per_reference_length=5.0) is None
    solid = empty.copy()
    solid[4:6, 1:3, 1:3] = True
    assert streamwise_clearances(solid, axis=0, direction=1, cells_per_reference_length=0.0) is None


# --- integration with run_general -----------------------------------------
def _tiny_domain(reference_length: float):
    from sstream.spec import Box, Domain, Fluid, Inlet, Outlet, Periodic

    box = Box(length=0.02, width=0.004, height=0.004, cells_streamwise=20)
    domain = Domain(
        shape=box,
        boundaries={
            "xmin": Inlet.into("xmin", 0.05),
            "xmax": Outlet(mode="fixed_density"),
            "ymin": Periodic(),
            "ymax": Periodic(),
            "zmin": Periodic(),
            "zmax": Periodic(),
        },
    )
    fluid = Fluid(
        speed=0.01,
        kinematic_viscosity=0.01 * reference_length / 50.0,
        reference_length=reference_length,
        density=1000.0,
    )
    return domain, fluid


def test_run_general_attaches_a_machine_readable_envelope(monkeypatch) -> None:
    from sstream import general
    from sstream.general import GeneralPlan, run_general

    # Keep the integration run to a few steps; the envelope is independent of
    # the flow-through coverage policy.
    monkeypatch.setattr(general, "MIN_FLOW_THROUGHS", 0.0)
    domain, fluid = _tiny_domain(reference_length=0.02)
    plan = GeneralPlan(
        domain=domain,
        fluid=fluid,
        steps=20,
        u_lattice=0.05,
        tau=0.65,
        dye=False,
        device="cpu",
    )
    result = run_general(plan)

    assert result.envelope["level"] in {"ok", "warning", "error"}
    assert result.validity == {
        "ok": "valid",
        "warning": "downgraded",
        "error": "invalid",
    }[result.envelope["level"]]
    assert result.envelope["source"].endswith("envelope.toml")
    assert set(result.envelope["values"]) <= set(INSIDE)
    # A body-free domain has no upstream/downstream clearance to measure, but
    # the resolution and flow metrics are always present.
    assert {"lattice_mach", "cells_per_reference_length", "density_variation"} <= set(
        result.envelope["values"]
    )
    assert result.frontal_blockage == pytest.approx(0.0)
    assert all("message" in finding for finding in result.envelope["findings"])


def test_under_resolved_body_is_downgraded_or_refused(monkeypatch) -> None:
    from sstream import general
    from sstream.general import GeneralPlan, run_general

    monkeypatch.setattr(general, "MIN_FLOW_THROUGHS", 0.0)
    # reference_length is half a cell, far below the hard 4-cell limit.
    domain, fluid = _tiny_domain(reference_length=0.0005)

    refused = GeneralPlan(
        domain=domain,
        fluid=fluid,
        steps=20,
        u_lattice=0.05,
        tau=0.65,
        dye=False,
        device="cpu",
        enforce_envelope=True,
    )
    with pytest.raises(EnvelopeError, match="cells across the reference length"):
        run_general(refused)

    downgraded = GeneralPlan(
        domain=domain,
        fluid=fluid,
        steps=20,
        u_lattice=0.05,
        tau=0.65,
        dye=False,
        device="cpu",
    )
    result = run_general(downgraded)
    assert result.validity == "invalid"
    assert any("reference length" in warning for warning in result.warnings)


def test_smagorinsky_is_off_by_default_and_never_validated() -> None:
    from sstream.general import GeneralPlan

    assert GeneralPlan.__dataclass_fields__["smagorinsky"].default == 0.0
    metric = default_envelope().metrics["smagorinsky"]
    assert metric.valid == 0.0
    assert metric.hard is None  # can only warn; never a hard refusal by itself


def test_a_smagorinsky_run_is_downgraded(monkeypatch) -> None:
    from sstream import general
    from sstream.general import GeneralPlan, run_general

    monkeypatch.setattr(general, "MIN_FLOW_THROUGHS", 0.0)
    domain, fluid = _tiny_domain(reference_length=0.02)
    plan = GeneralPlan(
        domain=domain,
        fluid=fluid,
        steps=20,
        u_lattice=0.05,
        tau=0.65,
        smagorinsky=0.05,
        dye=False,
        device="cpu",
    )
    result = run_general(plan)
    assert result.validity == "downgraded"
    assert any("Smagorinsky" in warning for warning in result.warnings)
    assert result.envelope["values"]["smagorinsky"] == pytest.approx(0.05)

