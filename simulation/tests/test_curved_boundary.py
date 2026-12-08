"""Tests for the staircase curved-boundary error measurement.

This is a pure NumPy study (no solver), so it runs fast and deterministically.
It must show that the discretized volume/area approaches the exact value as the
grid is refined, and that the local boundary position carries the documented
first-order bound.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from validation.curved_boundary import (
    CurvedBoundaryReport,
    cylinder_area_error,
    local_position_bound,
    run_study,
    sphere_volume_error,
)


@pytest.fixture(scope="module")
def report() -> CurvedBoundaryReport:
    return run_study((16, 32, 64, 128), trials=32)


def test_volume_and_area_converge_toward_the_exact_body(report: CurvedBoundaryReport) -> None:
    # Errors are not strictly monotone for every grid, but the finest grid must
    # be much better than the coarsest.
    assert report.sphere_volume_errors[-1] < 0.1 * report.sphere_volume_errors[0]
    assert report.cylinder_area_errors[-1] < 0.2 * report.cylinder_area_errors[0]


def test_observed_orders_are_at_least_first_order(report: CurvedBoundaryReport) -> None:
    assert report.sphere_order > 1.0
    assert report.cylinder_order > 1.0


def test_study_is_deterministic() -> None:
    first = run_study((16, 32, 64), trials=8)
    second = run_study((16, 32, 64), trials=8)
    assert first.sphere_volume_errors == second.sphere_volume_errors
    assert first.cylinder_area_errors == second.cylinder_area_errors


def test_local_position_bound_is_first_order() -> None:
    # Halving the cells halves the worst-case offset.
    assert local_position_bound(32) == pytest.approx(0.5 * local_position_bound(16))
    assert local_position_bound(10) == pytest.approx(np.sqrt(3.0) / 20.0)


def test_report_is_machine_readable_and_documented(report: CurvedBoundaryReport) -> None:
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["schema_version"] == 1
    assert payload["resolutions"] == [16, 32, 64, 128]
    assert payload["local_position_bound_finest"] == pytest.approx(
        local_position_bound(128)
    )
    markdown = report.to_markdown()
    assert "Tier C" in markdown
    assert "first-order" in markdown
    assert "Sphere observed order" in markdown


def test_non_uniform_finest_grids_are_rejected() -> None:
    with pytest.raises(ValueError, match="uniformly refined"):
        run_study((16, 20, 33), trials=2)


def test_study_needs_three_resolutions() -> None:
    with pytest.raises(ValueError, match="at least three"):
        run_study((16, 32), trials=2)


def test_single_grid_helpers_are_positive_and_finite() -> None:
    assert 0.0 < sphere_volume_error(16, trials=4) < 1.0
    assert 0.0 < cylinder_area_error(16, trials=4) < 1.0
