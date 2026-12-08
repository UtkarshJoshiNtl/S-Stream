"""Grid-convergence utilities: observed order, Richardson extrapolation, GCI.

A single grid never proves a result is mesh-converged.  This module implements
the standard three-grid procedure of Roache (1994, *J. Fluids Eng.* 116:405):

* the **observed order of accuracy** ``p`` from three solutions with a constant
  refinement ratio ``r``,
* **Richardson extrapolation** to the continuum value, and
* the **Grid Convergence Index** (GCI), an uncertainty band around the finest
  solution.

Given fine/medium/coarse values ``f1/f2/f3`` (all at the same physical state),
ordered from finest to coarsest grid, and ``r = h_medium/h_fine =
h_coarse/h_medium``::

    p     = ln |(f3 - f2) / (f2 - f1)| / ln(r)
    f_ext = f1 + (f1 - f2) / (r**p - 1)
    GCI   = Fs * |(f1 - f2) / f1| / (r**p - 1)

``Fs`` is a safety factor: 1.25 when the observed order is used directly (the
usual case), larger when the order is assumed.  The GCI is a *relative*
uncertainty; multiply by ``|f1|`` for an absolute band.

Only monotone, asymptotically convergent triplets are accepted.  If the
differences do not shrink consistently the observed order is meaningless, so
:func:`check_convergence` raises :class:`ConvergenceError` rather than
reporting a spurious order.  ``r`` must exceed 1.3 so round-off is unlikely to
dominate the differences.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# A refinement ratio below this is too small for the differences to stand out
# above round-off; the plan requires at least 1.3.
MIN_REFINEMENT_RATIO = 1.3
DEFAULT_SAFETY_FACTOR = 1.25


class ConvergenceError(ValueError):
    """Raised when a triplet of grids has no meaningful convergence order."""


@dataclass(frozen=True)
class Convergence:
    """Result of a three-grid convergence assessment.

    ``order`` is the observed order of accuracy, ``extrapolated`` the
    Richardson continuum estimate, ``gci_fine`` the relative GCI of the finest
    grid, and ``uncertainty`` the absolute band ``gci_fine * |finest|``.
    """

    order: float
    extrapolated: float
    gci_fine: float
    uncertainty: float


def observed_order(values: Sequence[float], refinement_ratio: float) -> float:
    """Observed order of accuracy from fine, medium, and coarse values.

    ``values`` must be ordered ``[fine, medium, coarse]``.
    """
    if len(values) != 3:
        raise ValueError("observed_order needs exactly three values (fine, medium, coarse)")
    if refinement_ratio <= MIN_REFINEMENT_RATIO:
        raise ValueError(
            f"refinement ratio {refinement_ratio:g} is below {MIN_REFINEMENT_RATIO:g}; "
            "use a coarser grid gap"
        )
    fine, medium, coarse = (float(v) for v in values)
    d_fine = medium - fine
    d_coarse = coarse - medium
    if d_fine == 0.0 or d_coarse == 0.0:
        raise ConvergenceError("solution is grid-independent: a difference is exactly zero")
    ratio = abs(d_coarse / d_fine)
    if ratio <= 0.0:
        raise ConvergenceError("could not form a positive difference ratio")
    order = math.log(ratio) / math.log(refinement_ratio)
    return order


def richardson_extrapolate(
    fine: float, medium: float, order: float, refinement_ratio: float
) -> float:
    """Richardson continuum estimate from the two finest grids."""
    denominator = refinement_ratio**order - 1.0
    if denominator == 0.0:
        raise ConvergenceError("degenerate Richardson denominator (order too small)")
    return fine + (fine - medium) / denominator


def check_convergence(
    values: Sequence[float],
    refinement_ratio: float,
    *,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
) -> Convergence:
    """Assess a fine/medium/coarse triplet and return order, extrapolation, GCI.

    Raises :class:`ConvergenceError` if the differences are not monotone
    (``|f3-f2|`` must exceed ``|f2-f1|`` for a positive order) or if the order
    is not positive.
    """
    fine, medium, coarse = (float(v) for v in values)
    d_fine = medium - fine
    d_coarse = coarse - medium
    # Asymptotic convergence requires the corrections to shrink toward the
    # fine grid with a consistent sign: |coarse-medium| > |medium-fine|.
    if d_fine == 0.0 or d_coarse == 0.0:
        raise ConvergenceError("solution is grid-independent: a difference is exactly zero")
    if d_fine * d_coarse < 0.0:
        raise ConvergenceError("non-monotone convergence: differences change sign")
    if abs(d_coarse) <= abs(d_fine):
        raise ConvergenceError(
            "non-converging triplet: the coarse-to-medium correction is not larger "
            "than the medium-to-fine one"
        )
    order = observed_order(values, refinement_ratio)
    if not math.isfinite(order) or order <= 0.0:
        raise ConvergenceError(f"observed order is not positive (p={order:g})")
    extrapolated = richardson_extrapolate(fine, medium, order, refinement_ratio)
    denominator = refinement_ratio**order - 1.0
    if fine == 0.0:
        raise ConvergenceError("cannot form a relative GCI around a zero value")
    gci_fine = safety_factor * abs(d_fine / fine) / denominator
    return Convergence(
        order=order,
        extrapolated=extrapolated,
        gci_fine=gci_fine,
        uncertainty=gci_fine * abs(fine),
    )


def refinement_study(
    levels: Sequence[tuple[float, float]],
    *,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
) -> Convergence:
    """Convenience wrapper for ``(grid_spacing, value)`` levels.

    Levels are sorted finest-first.  The spacing must be uniformly refined; the
    ratio is inferred from the first two spacings and checked against the third.
    """
    if len(levels) != 3:
        raise ValueError("refinement_study needs exactly three levels")
    ordered = sorted(levels, key=lambda level: level[0])
    spacings = [h for h, _ in ordered]
    values = [v for _, v in ordered]
    r = spacings[1] / spacings[0]
    if not math.isclose(spacings[2] / spacings[1], r, rel_tol=1e-6):
        raise ValueError("grid spacings are not uniformly refined")
    return check_convergence(values, r, safety_factor=safety_factor)
