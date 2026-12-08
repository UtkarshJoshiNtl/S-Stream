"""Tests for the grid-convergence study runner.

The runner is only useful if it reports a *real* order.  These tests run the
three-grid manufactured solution and assert the documented second order, a
positive GCI band, monotone error decay, and a JSON/Markdown report that a
reader (or CI) can consume.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from sstream.convergence import manufactured_taylor_green
from validation.convergence_study import (
    DEFAULT_SPEED,
    ConvergenceReport,
    run_study,
)


@pytest.fixture(scope="module")
def report() -> ConvergenceReport:
    return run_study((16, 32, 64))


def test_study_recovers_second_order(report: ConvergenceReport) -> None:
    assert report.convergence.order == pytest.approx(2.0, abs=0.2)
    assert report.refinement_ratio == pytest.approx(2.0)


def test_errors_decrease_with_refinement(report: ConvergenceReport) -> None:
    coarse, medium, fine = report.errors
    assert coarse > medium > fine > 0.0


def test_gci_is_a_positive_band_and_extrapolation_is_near_zero(
    report: ConvergenceReport,
) -> None:
    assert report.convergence.gci_fine > 0.0
    assert report.convergence.uncertainty >= 0.0
    # The manufactured solution is exact, so Richardson extrapolation of the
    # error must approach zero (within the same relative band as the order).
    assert abs(report.convergence.extrapolated) < 0.25 * report.errors[2]


def test_report_serializes_to_json(report: ConvergenceReport) -> None:
    payload = report.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["schema_version"] == 1
    assert decoded["study"] == "manufactured_taylor_green"
    assert decoded["resolutions"] == [16, 32, 64]
    assert decoded["observed_order"] == pytest.approx(report.convergence.order)
    assert len(decoded["errors"]) == 3


def test_markdown_report_contains_the_numbers(report: ConvergenceReport) -> None:
    markdown = report.to_markdown()
    assert "Grid convergence" in markdown
    assert "Observed order of accuracy" in markdown
    assert "GCI" in markdown
    for resolution in report.resolutions:
        assert str(resolution) in markdown


def test_non_uniform_resolutions_are_rejected() -> None:
    with pytest.raises(ValueError, match="uniformly refined"):
        run_study((16, 20, 64))


def test_study_needs_exactly_three_resolutions() -> None:
    with pytest.raises(ValueError, match="exactly three"):
        run_study((16, 32))


def test_manufactured_field_is_divergence_free() -> None:
    u, _ = manufactured_taylor_green(16, speed=DEFAULT_SPEED, tau=0.7)
    ux, uy = u[..., 0], u[..., 1]
    div = 0.5 * (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0)) + 0.5 * (
        np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)
    )
    assert np.abs(div).max() / DEFAULT_SPEED < 1e-10
