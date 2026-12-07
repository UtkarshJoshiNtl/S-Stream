"""S-Stream: a low-Reynolds-number LBM solver.

Two layers are exposed:

* The **spec layer** (:mod:`sstream.spec`) — composable, GPU-free domain
  descriptions: :class:`Box`, per-face :class:`Boundary` conditions
  (walls, vector inlets, outlets), :class:`Driver`, :class:`Solid`, and
  :class:`Fluid`.  Inlets and outlets are independent per face and the flow
  direction is not tied to any axis.
* The **run layer** (:mod:`sstream.run`) — :func:`run` solves a
  :class:`Domain` on the GPU and returns fields; :func:`channel`,
  :func:`cavity`, and :func:`porous` are ready-made case builders.
* The **general pipeline** (:mod:`sstream.general`) — :func:`run_general`
  solves any :class:`Domain` spec with force sampling, dye advection, and
  convergence detection.
* The **export module** (:mod:`sstream.export`) — :func:`export_result`
  writes all simulation data to standard formats for external visualization.
"""

from .export import export_domain, export_result
from .flowframe import FlowFrame
from .general import GeneralPlan, GeneralResult, run_general
from .run import RunResult, cavity, channel, porous, run
from .spec import (
    BodyForce,
    Boundary,
    Box,
    Domain,
    Driver,
    Fluid,
    Inlet,
    MaskSolid,
    Outlet,
    Periodic,
    ProceduralSolid,
    Solid,
    Wall,
    domain_to_lbm_config,
    solid_mask,
)
from .units import UnitConverter

__all__ = [
    "Box",
    "Periodic",
    "Wall",
    "Inlet",
    "Outlet",
    "Boundary",
    "BodyForce",
    "Driver",
    "ProceduralSolid",
    "MaskSolid",
    "Solid",
    "Fluid",
    "Domain",
    "domain_to_lbm_config",
    "solid_mask",
    "RunResult",
    "run",
    "channel",
    "cavity",
    "porous",
    "GeneralPlan",
    "GeneralResult",
    "run_general",
    "FlowFrame",
    "UnitConverter",
    "export_result",
    "export_domain",
]
