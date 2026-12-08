"""Registry of assertion-backed validation cases.

Adding a case means adding one entry here.  The runner and the ``--list``
output both read this mapping, so there is a single source of truth.
"""

from __future__ import annotations

from collections.abc import Callable

from validation.harness import ValidationCase

from .cavity_ghia import CavityGhiaCase
from .couette import CouetteCase
from .cylinder_re100 import CylinderRe100Case
from .poiseuille import PoiseuilleCase
from .stokes_sphere import StokesSphereCase
from .tesla_valve import TeslaValveCase
from .taylor_green import TaylorGreenCase
from .porous_kozeny import PorousKozenyCase

CaseFactory = Callable[..., ValidationCase]

CASES: dict[str, CaseFactory] = {
    CouetteCase.name: CouetteCase,
    PoiseuilleCase.name: PoiseuilleCase,
    TaylorGreenCase.name: TaylorGreenCase,
    CavityGhiaCase.name: CavityGhiaCase,
    CylinderRe100Case.name: CylinderRe100Case,
    StokesSphereCase.name: StokesSphereCase,
    TeslaValveCase.name: TeslaValveCase,
    PorousKozenyCase.name: PorousKozenyCase,
}

__all__ = ["CASES", "CaseFactory"]
