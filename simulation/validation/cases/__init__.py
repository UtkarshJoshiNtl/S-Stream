"""Registry of assertion-backed validation cases.

Adding a case means adding one entry here.  The runner and the ``--list``
output both read this mapping, so there is a single source of truth.
"""

from __future__ import annotations

from collections.abc import Callable

from validation.harness import ValidationCase

from .cavity_ghia import CavityGhiaCase
from .couette import CouetteCase
from .poiseuille import PoiseuilleCase
from .taylor_green import TaylorGreenCase

CaseFactory = Callable[..., ValidationCase]

CASES: dict[str, CaseFactory] = {
    CouetteCase.name: CouetteCase,
    PoiseuilleCase.name: PoiseuilleCase,
    TaylorGreenCase.name: TaylorGreenCase,
    CavityGhiaCase.name: CavityGhiaCase,
}

__all__ = ["CASES", "CaseFactory"]
