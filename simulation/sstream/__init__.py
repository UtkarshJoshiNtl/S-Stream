"""S-Stream: a low-Reynolds-number LBM sandbox.

Two layers are exposed:

* The **spec layer** (:mod:`sstream.spec`) — composable, GPU-free domain
  descriptions: :class:`Box`, per-face :class:`Boundary` conditions
  (walls, vector inlets, outlets), :class:`Driver`, :class:`Solid`, and
  :class:`Fluid`.  Inlets and outlets are independent per face and the flow
  direction is not tied to any axis.
* The **run layer** (:mod:`sstream.run`) — :func:`run` solves a
  :class:`Domain` on the GPU and returns fields; :func:`channel`,
  :func:`cavity`, and :func:`porous` are ready-made case builders.

The legacy wind-tunnel pipeline (:mod:`sstream.pipeline`) remains available
for the original application.
"""

from .spec import (
    BodyForce,
    Box,
    Boundary,
    Domain,
    Driver,
    Fluid,
    Inlet,
    MaskSolid,
    Outlet,
    Periodic,
    ProceduralSolid,
    Solid,
    VoxelizedMesh,
    Wall,
    domain_to_lbm_config,
    solid_mask,
)
from .run import RunResult, cavity, channel, porous, run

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
    "VoxelizedMesh",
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
]
