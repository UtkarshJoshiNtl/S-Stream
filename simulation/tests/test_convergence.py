"""Tests for the grid-convergence / GCI utilities.

Synthetic data with a known order is the honest way to test the estimator: if
it cannot recover ``p`` from ``f(h) = exact + C h**p`` it cannot be trusted on
solver output.
"""

from __future__ import annotations

import math

import pytest
from sstream.convergence import (
    MIN_REFINEMENT_RATIO,
    ConvergenceError,
    check_convergence,
    observed_order,
    refinement_study,
    richardson_extrapolate,
)

EXACT = 2.0
R = 2.0
H = [1.0, 0.5, 0.25]  # coarse, medium, fine spacings


def _samples(order: float, coefficient: float = 3.0) -> list[float]:
    """Fine, medium, coarse values of ``exact + C h**p``."""
    by_spacing = [EXACT + coefficient * h**order for h in H]
    return [by_spacing[2], by_spacing[1], by_spacing[0]]  # fine first


@pytest.mark.parametrize("order", [1.0, 1.5, 2.0, 3.0])
def test_recovers_the_synthetic_order(order: float) -> None:
    assert observed_order(_samples(order), R) == pytest.approx(order, rel=1e-9)


@pytest.mark.parametrize("order", [1.0, 2.0])
def test_richardson_recovers_the_exact_value(order: float) -> None:
    fine, medium, _ = _samples(order)
    assert richardson_extrapolate(fine, medium, order, R) == pytest.approx(EXACT, rel=1e-9)


@pytest.mark.parametrize("order", [1.0, 2.0])
def test_gci_band_contains_the_true_error(order: float) -> None:
    fine, medium, coarse = _samples(order)
    result = check_convergence([fine, medium, coarse], R)
    assert result.order == pytest.approx(order, rel=1e-9)
    assert result.extrapolated == pytest.approx(EXACT, rel=1e-9)
    assert abs(fine - EXACT) <= result.uncertainty
    assert result.gci_fine > 0.0


def test_safety_factor_scales_the_band() -> None:
    fine, medium, coarse = _samples(2.0)
    base = check_convergence([fine, medium, coarse], R)
    safe = check_convergence([fine, medium, coarse], R, safety_factor=3.0)
    assert safe.uncertainty == pytest.approx(base.uncertainty * 3.0 / 1.25)


def test_refinement_study_sorts_levels_finest_first() -> None:
    fine, medium, coarse = _samples(2.0)
    result = refinement_study([(1.0, coarse), (0.25, fine), (0.5, medium)])
    assert result.order == pytest.approx(2.0, rel=1e-9)
    assert result.extrapolated == pytest.approx(EXACT, rel=1e-9)


def test_non_uniform_spacing_is_rejected() -> None:
    with pytest.raises(ValueError, match="not uniformly refined"):
        refinement_study([(1.0, 3.0), (0.5, 2.5), (0.2, 2.2)])


def test_ratio_too_small_is_rejected() -> None:
    with pytest.raises(ValueError, match="refinement ratio"):
        observed_order([1.0, 2.0, 3.0], MIN_REFINEMENT_RATIO - 0.01)


def test_sign_change_is_rejected() -> None:
    with pytest.raises(ConvergenceError, match="non-monotone"):
        check_convergence([1.0, 2.0, 1.5], R)


def test_growing_fine_correction_is_rejected() -> None:
    # |medium-fine| is larger than |coarse-medium|: no positive order exists.
    with pytest.raises(ConvergenceError, match="non-converging"):
        check_convergence([2.0, 1.4, 1.2], R)


def test_zero_correction_is_rejected() -> None:
    with pytest.raises(ConvergenceError, match="exactly zero"):
        check_convergence([2.0, 2.0, 3.0], R)


def test_zero_value_cannot_form_relative_gci() -> None:
    # A genuine order but the finest value is zero, so relative GCI is undefined.
    with pytest.raises(ConvergenceError, match="relative GCI"):
        check_convergence([0.0, 1.0, 3.0], R)


def test_order_formula_matches_hand_calculation() -> None:
    # f = 1 + h**2 at h = 1, 0.5, 0.25 -> fine=1.0625, medium=1.25, coarse=2.
    p = observed_order([1.0625, 1.25, 2.0], 2.0)
    assert p == pytest.approx(math.log((2.0 - 1.25) / (1.25 - 1.0625)) / math.log(2.0))
