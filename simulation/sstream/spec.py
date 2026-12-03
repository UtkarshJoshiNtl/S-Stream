"""Composable domain specifications — true variability, no wind-tunnel coupling.

A :class:`Domain` is a rectangular :class:`Box` plus per-face boundary
conditions, an optional :class:`Solid`, and an optional :class:`Driver`.  The
six faces (``xmin/xmax/ymin/ymax/zmin/zmax``) are independent: each can be a
wall (no-slip / free-slip / moving), an inlet (prescribed velocity vector),
or an outlet (zero-gradient / fixed-density).  Multiple inlets and outlets
on different faces are supported, and the flow direction is not tied to any
axis.

Boundary-condition velocities and body forces are in *lattice units* (the
solver's native dimensionless units).  Physical units appear only in
:class:`Fluid` and :class:`Box`, which :func:`run` converts through
:class:`sstream.lattice.LatticeUnits`.

Nothing here imports Warp, PyVista, or Qt, so specs can be built and tested
without a GPU or a display.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .lbm import (
    BC_INLET,
    BC_OUTLET_FIXED_DENSITY,
    BC_OUTLET_ZERO_GRADIENT,
    BC_WALL_FREESLIP,
    BC_WALL_MOVING,
    BC_WALL_NOSLIP,
    FACE_AXIS,
    FACE_INDEX,
    FACE_SIDE,
    FaceBC,
    LbmConfig,
)
from .lattice import CS2, LatticeUnits

# Spec face names -> solver face names.  The spec uses explicit min/max names;
# the solver's WALL_FACES uses x0/x1/...  This mapping is the only place the
# two conventions meet.
SPEC_FACES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
_FACE_TO_SOLVER = {
    "xmin": "x0",
    "xmax": "x1",
    "ymin": "y0",
    "ymax": "y1",
    "zmin": "z0",
    "zmax": "z1",
}
# Unit vector pointing INTO the domain across each face.
_FACE_INWARD = {
    "xmin": (1.0, 0.0, 0.0),
    "xmax": (-1.0, 0.0, 0.0),
    "ymin": (0.0, 1.0, 0.0),
    "ymax": (0.0, -1.0, 0.0),
    "zmin": (0.0, 0.0, 1.0),
    "zmax": (0.0, 0.0, -1.0),
}


# ---------------------------------------------------------------------------
# Domain shape
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Box:
    """A rectangular lattice domain in metres.

    ``cells_streamwise`` sets the resolution along x; cells are cubic so the
    cross-section is rounded to whole cells (a few millimetres smaller than
    the nominal box).  x runs ``[0, length]``, y is centred on 0, and z runs
    ``[z_min, z_min + height]``.
    """

    length: float = 1.0
    width: float = 1.0
    height: float = 1.0
    cells_streamwise: int = 64
    z_min: float = 0.0

    def __post_init__(self) -> None:
        if self.length <= 0.0 or self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("Box dimensions must be positive")
        if self.cells_streamwise < 8:
            raise ValueError("cells_streamwise must be at least 8")

    @property
    def x_min(self) -> float:
        return 0.0

    @property
    def x_max(self) -> float:
        return self.length

    @property
    def y_min(self) -> float:
        return -self.width * 0.5

    @property
    def y_max(self) -> float:
        return self.width * 0.5

    @property
    def z_max(self) -> float:
        return self.z_min + self.height

    @property
    def bounds(self) -> tuple[float, float, float, float, float, float]:
        return (self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max)

    @property
    def cell_size(self) -> float:
        return self.length / self.cells_streamwise

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        size = self.cell_size
        return (
            self.cells_streamwise,
            max(1, round(self.width / size)),
            max(1, round(self.height / size)),
        )

    @property
    def grid_spacing(self) -> tuple[float, float, float]:
        size = self.cell_size
        return (size, size, size)

    @property
    def grid_origin(self) -> tuple[float, float, float]:
        """Centre of the first cell, so every point is a cell centre."""
        size = self.cell_size
        return (self.x_min + size * 0.5, self.y_min + size * 0.5, self.z_min + size * 0.5)

    @property
    def cell_count(self) -> int:
        nx, ny, nz = self.grid_shape
        return nx * ny * nz

    def with_resolution(self, cells_streamwise: int) -> "Box":
        from dataclasses import replace

        return replace(self, cells_streamwise=int(cells_streamwise))


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Periodic:
    """Periodic boundary; both faces on the axis must be Periodic."""


@dataclass(frozen=True)
class Wall:
    """A solid wall.  ``kind`` is ``no_slip`` (default), ``free_slip``, or
    ``moving``.  For ``moving``, ``velocity`` is the wall's velocity vector in
    lattice units (tangential components drive the fluid)."""

    kind: str = "no_slip"
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.kind not in ("no_slip", "free_slip", "moving"):
            raise ValueError(f"Wall kind must be no_slip/free_slip/moving, got {self.kind!r}")


@dataclass(frozen=True)
class Inlet:
    """A velocity inlet: equilibrium at the prescribed velocity vector.

    ``velocity`` is in lattice units and should point INTO the domain.  Use
    :meth:`into` to build one that points inward across a given face.
    """

    velocity: tuple[float, float, float]

    @classmethod
    def into(cls, face: str, speed: float) -> "Inlet":
        """An inlet of magnitude ``speed`` (lattice units) entering across ``face``."""
        if face not in _FACE_INWARD:
            raise ValueError(f"unknown face {face!r}; expected one of {SPEC_FACES}")
        n = _FACE_INWARD[face]
        return cls(velocity=(n[0] * speed, n[1] * speed, n[2] * speed))


@dataclass(frozen=True)
class Outlet:
    """An outlet.  ``mode`` is ``zero_gradient`` (copy upstream) or
    ``fixed_density`` (equilibrium at rho=1 with upstream velocity)."""

    mode: str = "zero_gradient"

    def __post_init__(self) -> None:
        if self.mode not in ("zero_gradient", "fixed_density"):
            raise ValueError(f"Outlet mode must be zero_gradient/fixed_density, got {self.mode!r}")


Boundary = Periodic | Wall | Inlet | Outlet


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BodyForce:
    """A uniform body force in lattice units.  This is also how a pressure
    gradient is applied (a constant force along the gradient direction)."""

    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0

    @property
    def vector(self) -> tuple[float, float, float]:
        return (float(self.fx), float(self.fy), float(self.fz))


Driver = BodyForce


# ---------------------------------------------------------------------------
# Solids
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProceduralSolid:
    """An analytic solid defined by a shape and parameters, in Box metres.

    ``shape`` is one of ``sphere``, ``cylinder``, ``sphere_array``, or
    ``porous``.  Coordinates are in the Box frame (x in [0,length], y centred,
    z in [z_min, z_min+height]); the mask generator converts to cell indices.
    """

    shape: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.shape not in ("sphere", "cylinder", "sphere_array", "porous"):
            raise ValueError(
                f"unknown procedural shape {self.shape!r}; "
                "expected sphere/cylinder/sphere_array/porous"
            )


@dataclass(frozen=True)
class VoxelizedMesh:
    """A surface mesh voxelized onto the Box grid.

    ``path`` is an OBJ/STL/PLY file, or ``mesh`` a PyVista PolyData already in
    the Box frame (metres).  ``supersample`` is the sub-cell sampling factor.
    """

    path: str | None = None
    mesh: Any | None = None
    supersample: int = 2

    def __post_init__(self) -> None:
        if self.path is None and self.mesh is None:
            raise ValueError("VoxelizedMesh needs a path or a mesh")
        if self.supersample < 1:
            raise ValueError("supersample must be at least 1")


@dataclass(frozen=True)
class MaskSolid:
    """A raw boolean solid mask (escape hatch).  Shape must match the grid."""

    mask: np.ndarray


Solid = ProceduralSolid | VoxelizedMesh | MaskSolid


# ---------------------------------------------------------------------------
# Fluid
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fluid:
    """Fluid properties in SI units, plus a reference length for Re."""

    speed: float = 1.0
    density: float = 1.0
    kinematic_viscosity: float = 1.0e-3
    reference_length: float = 1.0

    def __post_init__(self) -> None:
        if self.speed <= 0.0:
            raise ValueError("speed must be positive")
        if self.density <= 0.0:
            raise ValueError("density must be positive")
        if self.kinematic_viscosity <= 0.0:
            raise ValueError("kinematic_viscosity must be positive")

    @property
    def reynolds(self) -> float:
        return self.speed * self.reference_length / self.kinematic_viscosity


# ---------------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Domain:
    """A complete simulation domain: shape + boundaries + solid + driver."""

    shape: Box
    boundaries: dict[str, Boundary] = field(default_factory=dict)
    solid: Solid | None = None
    driving: Driver | None = None

    def __post_init__(self) -> None:
        unknown = set(self.boundaries) - set(SPEC_FACES)
        if unknown:
            raise ValueError(f"unknown faces {sorted(unknown)}; expected {SPEC_FACES}")
        # Periodic axes: both faces must be Periodic (or absent -> wall).
        for axis, (lo, hi) in {
            "x": ("xmin", "xmax"),
            "y": ("ymin", "ymax"),
            "z": ("zmin", "zmax"),
        }.items():
            lo_bc = self.boundaries.get(lo)
            hi_bc = self.boundaries.get(hi)
            lo_per = isinstance(lo_bc, Periodic)
            hi_per = isinstance(hi_bc, Periodic)
            if lo_per != hi_per:
                raise ValueError(
                    f"axis {axis!r} has Periodic on only one face; "
                    "both faces on a periodic axis must be Periodic"
                )

    @property
    def periodic(self) -> tuple[bool, bool, bool]:
        """Per-axis periodicity derived from the boundary spec."""
        return (
            isinstance(self.boundaries.get("xmin"), Periodic),
            isinstance(self.boundaries.get("ymin"), Periodic),
            isinstance(self.boundaries.get("zmin"), Periodic),
        )


# ---------------------------------------------------------------------------
# Conversion to solver config
# ---------------------------------------------------------------------------
def _boundary_to_face_bc(boundary: Boundary) -> FaceBC:
    """Map a spec Boundary to a solver FaceBC."""
    if isinstance(boundary, Periodic):
        # Periodic faces are handled by the axis flag; the wall code is
        # irrelevant.  Use no-slip as a harmless placeholder.
        return FaceBC(BC_WALL_NOSLIP)
    if isinstance(boundary, Wall):
        if boundary.kind == "free_slip":
            return FaceBC(BC_WALL_FREESLIP)
        if boundary.kind == "moving":
            return FaceBC(BC_WALL_MOVING, tuple(boundary.velocity))
        return FaceBC(BC_WALL_NOSLIP)
    if isinstance(boundary, Inlet):
        return FaceBC(BC_INLET, tuple(boundary.velocity))
    if isinstance(boundary, Outlet):
        kind = BC_OUTLET_FIXED_DENSITY if boundary.mode == "fixed_density" else BC_OUTLET_ZERO_GRADIENT
        return FaceBC(kind)
    raise TypeError(f"unknown boundary type {type(boundary).__name__}")


def domain_to_lbm_config(
    domain: Domain,
    *,
    tau: float,
    smagorinsky: float = 0.0,
    device: str | None = None,
    block_dim: int | None = None,
    gauge_pressure: bool = True,
) -> LbmConfig:
    """Build an :class:`LbmConfig` from a :class:`Domain`.

    ``tau`` and ``smagorinsky`` come from :class:`LatticeUnits` (see
    :func:`run`).  Boundary velocities and body forces are already in lattice
    units.
    """
    shape = domain.shape.grid_shape
    boundaries: dict[str, FaceBC] = {}
    for spec_face, boundary in domain.boundaries.items():
        solver_face = _FACE_TO_SOLVER[spec_face]
        boundaries[solver_face] = _boundary_to_face_bc(boundary)

    body_force = (0.0, 0.0, 0.0)
    if isinstance(domain.driving, BodyForce):
        body_force = domain.driving.vector

    return LbmConfig(
        shape=shape,
        tau=tau,
        smagorinsky=smagorinsky,
        body_force=body_force,
        periodic=domain.periodic,
        boundaries=boundaries,
        gauge_pressure=gauge_pressure,
        device=device,
        block_dim=block_dim,
    )


# ---------------------------------------------------------------------------
# Solid mask generation
# ---------------------------------------------------------------------------
def _physical_to_index(box: Box, point: tuple[float, float, float]) -> tuple[float, float, float]:
    """Box-frame metres -> fractional cell indices."""
    ox, oy, oz = box.grid_origin
    size = box.cell_size
    return (
        (point[0] - ox) / size,
        (point[1] - oy) / size,
        (point[2] - oz) / size,
    )


def _procedural_mask(solid: ProceduralSolid, box: Box) -> np.ndarray:
    """Generate an analytic boolean mask for a procedural solid."""
    shape = box.grid_shape
    size = box.cell_size
    origin = np.asarray(box.grid_origin, dtype=float)
    p = solid.params

    # Cell-centre coordinates in Box metres.
    xs = origin[0] + np.arange(shape[0]) * size
    ys = origin[1] + np.arange(shape[1]) * size
    zs = origin[2] + np.arange(shape[2]) * size
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    mask = np.zeros(shape, dtype=bool)

    if solid.shape == "sphere":
        center = p.get("center", (box.length * 0.5, 0.0, box.z_min + box.height * 0.5))
        radius = float(p.get("radius", box.height * 0.2))
        mask = (X - center[0]) ** 2 + (Y - center[1]) ** 2 + (Z - center[2]) ** 2 <= radius**2

    elif solid.shape == "cylinder":
        center = p.get("center", (box.length * 0.5, 0.0, box.z_min + box.height * 0.5))
        radius = float(p.get("radius", box.height * 0.2))
        axis = p.get("axis", "z")  # cylinder axis: x, y, or z
        r2 = (X - center[0]) ** 2 + (Y - center[1]) ** 2 + (Z - center[2]) ** 2
        if axis == "z":
            mask = (X - center[0]) ** 2 + (Y - center[1]) ** 2 <= radius**2
        elif axis == "y":
            mask = (X - center[0]) ** 2 + (Z - center[2]) ** 2 <= radius**2
        else:  # x
            mask = (Y - center[1]) ** 2 + (Z - center[2]) ** 2 <= radius**2

    elif solid.shape == "sphere_array":
        # A simple cubic lattice of spheres (porous-medium-like).
        centers = p.get("centers")
        radius = float(p.get("radius", size * 1.5))
        if centers is None:
            # Default: a 3x3x3 grid of spheres filling the box.
            nx, ny, nz = shape
            centers = []
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        centers.append(
                            (
                                box.x_min + box.length * (i + 0.5) / 3.0,
                                box.y_min + box.width * (j + 0.5) / 3.0,
                                box.z_min + box.height * (k + 0.5) / 3.0,
                            )
                        )
        for c in centers:
            mask |= (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= radius**2

    elif solid.shape == "porous":
        # Random porous medium: a fraction of cells solid, clustered by a
        # smoothed random field.  ``porosity`` is the fluid fraction.
        porosity = float(p.get("porosity", 0.7))
        seed = int(p.get("seed", 0))
        rng = np.random.default_rng(seed)
        # Smooth random field via a few random spheres as obstacles.
        n_obstacles = int(p.get("obstacles", 200))
        radius = float(p.get("radius", size * 2.0))
        for _ in range(n_obstacles):
            c = (
                rng.uniform(box.x_min, box.x_max),
                rng.uniform(box.y_min, box.y_max),
                rng.uniform(box.z_min, box.z_max),
            )
            mask |= (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= radius**2
        # Thin to the requested porosity by randomly clearing solid cells.
        solid_idx = np.argwhere(mask)
        if solid_idx.size:
            keep = rng.random(len(solid_idx)) < (1.0 - porosity) / max(1.0 - porosity, 1e-9)
            # Simpler: randomly clear a fraction to hit porosity target.
            target_solid = int((1.0 - porosity) * mask.size)
            current = int(mask.sum())
            if current > target_solid:
                clear_count = current - target_solid
                flat = np.flatnonzero(mask.ravel())
                to_clear = rng.choice(flat, size=min(clear_count, len(flat)), replace=False)
                mask.ravel()[to_clear] = False

    return mask


def solid_mask(solid: Solid, box: Box) -> np.ndarray:
    """Generate the boolean solid mask for a Domain's solid on the Box grid."""
    shape = box.grid_shape
    if isinstance(solid, MaskSolid):
        mask = np.asarray(solid.mask, dtype=bool)
        if mask.shape != shape:
            raise ValueError(f"MaskSolid shape {mask.shape} does not match grid {shape}")
        return mask
    if isinstance(solid, ProceduralSolid):
        return _procedural_mask(solid, box)
    if isinstance(solid, VoxelizedMesh):
        from .voxelize import voxelize

        # voxelize expects an object with grid_shape/cell_size/grid_origin/
        # grid_spacing; Box provides all of them.
        if solid.mesh is not None:
            mesh = solid.mesh
        else:
            import pyvista as pv

            mesh = pv.read(solid.path)
        result = voxelize(mesh, box, supersample=solid.supersample)  # type: ignore[arg-type]
        return result.solid
    raise TypeError(f"unknown solid type {type(solid).__name__}")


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
    "SPEC_FACES",
    "LatticeUnits",
    "CS2",
]
