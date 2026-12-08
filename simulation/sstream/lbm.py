"""D3Q19 lattice-Boltzmann solver (structure-of-arrays layout).

One launch per step: pull streaming with half-way bounce-back, then BGK
collision with a Guo body force and optional Smagorinsky eddy viscosity.

Memory layout
    Populations are stored as ``f[q, x, y, z]`` (SoA).  Warp maps the last
    launch axis to the fastest-varying thread index, so neighbouring threads
    (consecutive ``z``) touch consecutive addresses for every population and
    global loads/stores coalesce.  The old ``f[x, y, z, q]`` layout put
    neighbouring threads 76 bytes apart.  The 19 streamed populations are
    loaded once into a register vector and reused for the moments, the
    Smagorinsky stress and the collision, instead of re-reading global memory.

Boundaries
    ``periodic`` is a per-axis flag.  A non-periodic face that is not the
    inlet or outlet has a wall treatment selected by ``wall_modes`` (a mapping
    from ``x0/x1/y0/y1/z0/z1`` to ``"no_slip"`` or ``"free_slip"``).  The
    default is no-slip half-way bounce-back: streaming from outside the grid
    is replaced by the opposite population from the current cell, which places
    the wall half a cell outside the face.  ``"free_slip"`` uses specular
    reflection (only the normal component flips), which conserves tangential
    momentum.  The x faces are overwritten by the inlet/outlet kernel when
    ``inlet_speed > 0``.

    With ``inlet_speed > 0`` the x=0 face is reset to equilibrium every step.
    The x=nx-1 face either copies its neighbour (``outlet_mode="zero_gradient"``,
    the historical behaviour) or is rebuilt as equilibrium at rho=1 with the
    neighbour's velocity (``outlet_mode="fixed_density"``).  ``tau`` is a
    relaxation time, not a physical viscosity; see
    :class:`sstream.lattice.LatticeUnits` for the conversion.

Force direction
    ``wall_force`` is the momentum handed to the *solid* by the fluid, so a
    car's drag is the x-component summed over its cells.

Warp restrictions that shaped this file: kernels may not read Python tuples
(direction and weight tables are device arrays), and the direction loop must
be a plain ``range(19)``.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import warp as wp

from .lattice import CS2, DIRECTIONS, OPPOSITE, TAU_MIN, WEIGHTS

_INITIALISED = False

# Stability validation reads the full rho/u fields back to the host (~140 MB
# of PCIe traffic on a large grid), so it runs every this-many steps instead
# of every step.  64 steps is still early enough to catch a blow-up before it
# wastes an hour of compute.
VALIDATE_EVERY = 64

# Set SSTREAM_PROFILE=1 to split solver.step() wall time into kernel launches
# vs host readback (validate).  A "validate" share near 100% means the GPU is
# idle waiting for the CPU — the signature of a host-side bottleneck.
_PROFILE = os.environ.get("SSTREAM_PROFILE") == "1"

vec19 = wp.types.vector(length=19, dtype=wp.float32)

# Boundary configuration.  Faces are named by axis and low/high side; the
# order below is the order of the integer codes passed to the kernels.
WALL_FACES = ("x0", "x1", "y0", "y1", "z0", "z1")
# "no_slip": half-way bounce-back (code 0).  "free_slip": specular reflection,
# normal velocity component flipped (code 1).  "moving": bounce-back plus an
# injection of the wall's tangential momentum,
#   f_i -> f_opposite + 2 * w_i * rho * (c_i . u_wall) / cs2,
# with u_wall = (moving_wall_speed, 0, 0) (code 2).  The moving wall is a domain
# boundary, so it never contributes to the body force.
#
# Corner precedence: a population link can violate two faces at once (grid
# edges/corners).  The kernel composes the specular maps of every free-slip
# face, but a single no-slip face forces full bounce-back, and a single
# "moving" face wins over everything else (bounce-back plus the wall-momentum
# injection, applied once).  So the effective order is moving > no_slip >
# free_slip.  This is pinned by tests/test_wall_modes.py.
WALL_MODE_CODES = {"no_slip": 0, "free_slip": 1, "moving": 2}
OUTLET_MODE_CODES = {"zero_gradient": 0, "fixed_density": 1}

# Per-face boundary-condition kinds.  Wall kinds (0-2) reuse WALL_MODE_CODES
# and are handled inside the step kernel during streaming.  Inlet/outlet
# kinds (3-5) are overwritten by the BC kernel after each step, so any face
# can independently be a wall, an inlet (prescribed velocity vector), or an
# outlet.  This is what makes inlets and outlets independent and allows
# multiple inlets/outlets on different faces.
BC_WALL_NOSLIP = 0
BC_WALL_FREESLIP = 1
BC_WALL_MOVING = 2
BC_INLET = 3
BC_OUTLET_ZERO_GRADIENT = 4
BC_OUTLET_FIXED_DENSITY = 5

# Face indices, matching WALL_FACES order.  Used to index per-face arrays.
FACE_INDEX = {"x0": 0, "x1": 1, "y0": 2, "y1": 3, "z0": 4, "z1": 5}
# Axis (0=x,1=y,2=z) and side (0=low,1=high) for each face.
FACE_AXIS = {"x0": 0, "x1": 0, "y0": 1, "y1": 1, "z0": 2, "z1": 2}
FACE_SIDE = {"x0": 0, "x1": 1, "y0": 0, "y1": 1, "z0": 0, "z1": 1}

# Default wind-tunnel walls: every face specular (free-slip).  The
# moving-floor variant below stays available as an option, but it can go
# unstable at floor/body corners, so free-slip is the safe default.
FREE_SLIP_TUNNEL_MODES = {
    "y0": "free_slip",
    "y1": "free_slip",
    "z0": "free_slip",
    "z1": "free_slip",
}
# Moving-floor tunnel walls (opt-in): the floor (z0) travels with the inlet
# stream so the vehicle does not sit in a thick no-slip boundary layer; the
# sides and roof are specular so they do not build a slowly growing boundary
# layer, and the outlet pins rho = 1 so mass cannot accumulate in a closed
# tunnel.
TUNNEL_WALL_MODES = {
    "y0": "free_slip",
    "y1": "free_slip",
    "z0": "moving",
    "z1": "free_slip",
}
# Validation tunnels: every wall free-slip so a centred body sees textbook-like
# confinement with no floor boundary layer at all.
VALIDATION_WALL_MODES = {
    "y0": "free_slip",
    "y1": "free_slip",
    "z0": "free_slip",
    "z1": "free_slip",
}
TUNNEL_OUTLET_MODE = "fixed_density"


def _ensure_warp() -> None:
    global _INITIALISED
    if not _INITIALISED:
        wp.init()
        _INITIALISED = True


def pick_device() -> str:
    """Return a usable Warp device: CUDA when present, else CPU."""
    _ensure_warp()
    return "cuda" if wp.get_cuda_devices() else "cpu"


@dataclass(frozen=True)
class FaceBC:
    """One face's boundary condition, in solver-native lattice units.

    ``kind`` is one of the ``BC_*`` codes.  ``velocity`` is the prescribed
    velocity vector for an inlet (``BC_INLET``) or a moving wall
    (``BC_WALL_MOVING``); it is ignored for the other kinds.  For an inlet
    the vector should point into the domain; for a moving wall it is the
    wall's tangential velocity.
    """

    kind: int
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class LbmConfig:
    """Everything the solver needs that is not the solid mask.

    Boundary conditions are per-face and independent: each of the six faces
    (``x0/x1/y0/y1/z0/z1``) can be a wall (no-slip / free-slip / moving), an
    inlet (prescribed velocity vector), or an outlet (zero-gradient /
    fixed-density).  Multiple inlets and outlets on different faces are
    supported.  Provide them via ``boundaries``; the legacy
    ``inlet_speed``/``wall_modes``/``outlet_mode``/``moving_wall_speed``
    fields are still accepted and mapped onto the x-driven wind-tunnel
    pattern for backward compatibility.
    """

    shape: tuple[int, int, int]
    tau: float = 0.6
    smagorinsky: float = 0.0
    body_force: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Optional spatially varying body force in lattice units, shape
    # (nx, ny, nz, 3).  Mutually exclusive with ``body_force``.  This is the
    # hook used by the method of manufactured solutions.
    body_force_field: np.ndarray | None = None
    periodic: tuple[bool, bool, bool] = (True, False, True)
    # Per-face boundary conditions.  Keys are a subset of WALL_FACES; omitted
    # faces default to no-slip walls.  When None, the legacy fields below
    # are used to build the wind-tunnel pattern.
    boundaries: dict[str, FaceBC] | None = None
    # --- legacy wind-tunnel fields (used only when boundaries is None) ---
    inlet_speed: float = 0.0
    wall_modes: dict[str, str] = field(default_factory=dict)
    outlet_mode: str = "zero_gradient"
    moving_wall_speed: float = 0.0
    # Subtract the rest-state equilibrium population w_i * rho_ref from each
    # bounce-back force link.  Without it a body resting on a wall sees an
    # unbalanced ambient pressure of cs2*rho ~ 0.33 (a dynamic pressure of
    # ~0.0012), which swamps Cl/Cz.  The net drag of a closed body is
    # unchanged to floating-point precision.
    gauge_pressure: bool = True
    # Refuse (default) a solid mask that sits on an inlet or outlet plane.
    # A body crossing the inflow/outflow plane is almost always a modelling
    # error: the boundary condition overwrites the cells and the reported
    # force is meaningless.  Set True only for a deliberate, documented case.
    allow_solid_on_boundary: bool = False
    device: str | None = None
    # CUDA block dimension for the step kernel.  None uses Warp's default (256).
    # Benchmarking shows 256 is optimal for this kernel on RTX 2050.
    block_dim: int | None = None

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or min(self.shape) < 2:
            raise ValueError("shape must have three axes of at least two cells")
        if self.tau < TAU_MIN:
            raise ValueError(
                f"tau must be at least TAU_MIN ({TAU_MIN}) or the scheme is unstable"
            )
        if self.smagorinsky < 0.0:
            raise ValueError("smagorinsky cannot be negative")
        if self.inlet_speed < 0.0:
            raise ValueError("inlet_speed cannot be negative")
        if self.moving_wall_speed < 0.0:
            raise ValueError("moving_wall_speed cannot be negative")
        if self.body_force_field is not None:
            field_shape = np.asarray(self.body_force_field).shape
            expected = self.shape + (3,)
            if field_shape != expected:
                raise ValueError(
                    f"body_force_field shape {field_shape} does not match "
                    f"(nx, ny, nz, 3) = {expected}"
                )
            if any(self.body_force):
                raise ValueError("set either body_force or body_force_field, not both")

        self.wall_modes = dict(self.wall_modes)
        unknown = set(self.wall_modes) - set(WALL_FACES)
        if unknown:
            raise ValueError(f"unknown wall faces {sorted(unknown)}; expected {WALL_FACES}")
        for face, mode in self.wall_modes.items():
            if mode not in WALL_MODE_CODES:
                raise ValueError(
                    f"wall mode for '{face}' must be one of {sorted(WALL_MODE_CODES)}, got {mode!r}"
                )
        if self.outlet_mode not in OUTLET_MODE_CODES:
            raise ValueError(
                f"outlet_mode must be one of {sorted(OUTLET_MODE_CODES)}, got {self.outlet_mode!r}"
            )

        self._face_bcs = self._normalize_boundaries()
        # Step-kernel wall codes: walls keep their code, inlet/outlet faces
        # are treated as no-slip during streaming (harmless; the BC kernel
        # overwrites them after the step).
        self._wall_codes = tuple(
            self._face_bcs[face].kind if self._face_bcs[face].kind <= BC_WALL_MOVING else BC_WALL_NOSLIP
            for face in WALL_FACES
        )
        # Faces that need the BC kernel (inlet/outlet), in WALL_FACES order.
        self._bc_faces = [
            face for face in WALL_FACES if self._face_bcs[face].kind >= BC_INLET
        ]

    def _normalize_boundaries(self) -> dict[str, FaceBC]:
        """Build the per-face BC map from ``boundaries`` or legacy fields."""
        if self.boundaries is not None:
            unknown = set(self.boundaries) - set(WALL_FACES)
            if unknown:
                raise ValueError(f"unknown boundary faces {sorted(unknown)}; expected {WALL_FACES}")
            bcs: dict[str, FaceBC] = {}
            for face in WALL_FACES:
                bc = self.boundaries.get(face, FaceBC(BC_WALL_NOSLIP))
                if not isinstance(bc, FaceBC):
                    raise TypeError(f"boundary for {face!r} must be a FaceBC, got {type(bc).__name__}")
                if bc.kind < BC_WALL_NOSLIP or bc.kind > BC_OUTLET_FIXED_DENSITY:
                    raise ValueError(f"invalid BC kind {bc.kind} for face {face!r}")
                bcs[face] = bc
            self._validate_bc_axes(bcs)
            return bcs

        # Legacy wind-tunnel pattern.
        if self.inlet_speed > 0.0 and self.periodic[0]:
            raise ValueError("an inlet and x-periodicity describe two different tunnels")
        has_inlet = self.inlet_speed > 0.0 and not self.periodic[0]
        outlet_kind = (
            BC_OUTLET_FIXED_DENSITY if self.outlet_mode == "fixed_density" else BC_OUTLET_ZERO_GRADIENT
        )
        bcs = {}
        for face in WALL_FACES:
            if has_inlet and face == "x0":
                bcs[face] = FaceBC(BC_INLET, (self.inlet_speed, 0.0, 0.0))
            elif has_inlet and face == "x1":
                bcs[face] = FaceBC(outlet_kind)
            else:
                mode = self.wall_modes.get(face, "no_slip")
                if mode == "moving":
                    bcs[face] = FaceBC(BC_WALL_MOVING, (self.moving_wall_speed, 0.0, 0.0))
                elif mode == "free_slip":
                    bcs[face] = FaceBC(BC_WALL_FREESLIP)
                else:
                    bcs[face] = FaceBC(BC_WALL_NOSLIP)
        return bcs

    def _validate_bc_axes(self, bcs: dict[str, FaceBC]) -> None:
        """Inlets/outlets cannot live on a periodic axis."""
        for face, bc in bcs.items():
            if bc.kind >= BC_INLET and self.periodic[FACE_AXIS[face]]:
                raise ValueError(
                    f"face {face!r} has an inlet/outlet BC but its axis is periodic"
                )

    @property
    def face_bcs(self) -> dict[str, FaceBC]:
        """The normalized per-face boundary conditions."""
        return dict(self._face_bcs)


@wp.kernel
def _init_kernel(
    f: wp.array4d(dtype=wp.float32),
    solid: wp.array3d(dtype=wp.uint8),
    dirs: wp.array1d(dtype=wp.vec3i),
    weights: wp.array1d(dtype=wp.float32),
    rho_field: wp.array3d(dtype=wp.float32),
    u_field: wp.array3d(dtype=wp.vec3),
    ux: float,
    uy: float,
    uz: float,
    cs2: float,
):
    x, y, z = wp.tid()
    rho_field[x, y, z] = 1.0
    u_field[x, y, z] = wp.vec3(ux, uy, uz)
    if solid[x, y, z] != wp.uint8(0):
        u_field[x, y, z] = wp.vec3(0.0, 0.0, 0.0)
        for i in range(19):
            f[i, x, y, z] = 0.0
        return
    speed2 = ux * ux + uy * uy + uz * uz
    for i in range(19):
        c = dirs[i]
        cu = float(c[0]) * ux + float(c[1]) * uy + float(c[2]) * uz
        f[i, x, y, z] = weights[i] * (
            1.0 + cu / cs2 + 0.5 * cu * cu / (cs2 * cs2) - 0.5 * speed2 / cs2
        )


@wp.kernel
def _bc_kernel(
    f: wp.array4d(dtype=wp.float32),
    solid: wp.array3d(dtype=wp.uint8),
    dirs: wp.array1d(dtype=wp.vec3i),
    weights: wp.array1d(dtype=wp.float32),
    nx: int,
    ny: int,
    nz: int,
    face_axis: int,
    face_side: int,
    face_index: int,
    bc_kind: int,
    face_role: wp.array1d(dtype=wp.int32),
    iux: float,
    iuy: float,
    iuz: float,
    cs2: float,
):
    """Overwrite one face's fluid cells with its boundary condition.

    ``face_axis`` is 0/1/2 (x/y/z) and ``face_side`` is 0 (low) / 1 (high).
    The launch is over the 2D plane perpendicular to the face normal.  An
    inlet sets equilibrium at the prescribed velocity vector; an outlet
    either copies the inward neighbour (zero-gradient) or rebuilds
    equilibrium at rho=1 with the inward neighbour's velocity
    (fixed-density).  Because each face is handled independently, any
    combination of inlets and outlets on different faces is possible.

    Edge/corner precedence is explicit and deterministic: a **wall wins over
    an inlet/outlet**, and among two non-wall BC faces sharing an edge the
    face earliest in ``WALL_FACES`` order wins.  A cell on a higher-priority
    face is left as the streaming kernel produced it.  Faces on a periodic
    axis are inactive (role 0) and never take part in precedence: the seam
    cell is an ordinary fluid cell on both sides.
    """
    i, j = wp.tid()
    # Face cell (cx,cy,cz) and inward/upstream neighbour (ox,oy,oz).
    if face_axis == 0:
        cx = 0 if face_side == 0 else nx - 1
        ox = 1 if face_side == 0 else nx - 2
        cy = i
        cz = j
        oy = cy
        oz = cz
    elif face_axis == 1:
        cy = 0 if face_side == 0 else ny - 1
        oy = 1 if face_side == 0 else ny - 2
        cx = i
        cz = j
        ox = cx
        oz = cz
    else:
        cz = 0 if face_side == 0 else nz - 1
        oz = 1 if face_side == 0 else nz - 2
        cx = i
        cy = j
        ox = cx
        oy = cy

    if solid[cx, cy, cz] != wp.uint8(0):
        return

    # --- edge/corner precedence -------------------------------------------
    # Walk the other five faces.  If this cell also lies on a wall face the
    # wall wins; if it lies on an earlier non-wall BC face that face wins.
    # Periodic-axis faces have role 0 and are ignored.
    for other in range(6):
        if other == face_index:
            continue
        role = face_role[other]
        if role == 0:
            continue
        on_other = 0
        if other == 0:
            on_other = 1 if cx == 0 else 0
        elif other == 1:
            on_other = 1 if cx == nx - 1 else 0
        elif other == 2:
            on_other = 1 if cy == 0 else 0
        elif other == 3:
            on_other = 1 if cy == ny - 1 else 0
        elif other == 4:
            on_other = 1 if cz == 0 else 0
        else:
            on_other = 1 if cz == nz - 1 else 0
        if on_other == 1:
            if role == 1:
                return
            if other < face_index:
                return

    if bc_kind == BC_INLET:
        speed2 = iux * iux + iuy * iuy + iuz * iuz
        for q in range(19):
            c = dirs[q]
            cu = float(c[0]) * iux + float(c[1]) * iuy + float(c[2]) * iuz
            f[q, cx, cy, cz] = weights[q] * (
                1.0 + cu / cs2 + 0.5 * cu * cu / (cs2 * cs2) - 0.5 * speed2 / cs2
            )
    elif bc_kind == BC_OUTLET_ZERO_GRADIENT:
        for q in range(19):
            f[q, cx, cy, cz] = f[q, ox, oy, oz]
    else:  # BC_OUTLET_FIXED_DENSITY
        # Fixed-density equilibrium outlet: take the velocity from the
        # inward cell but reset the density to one.  A zero-gradient outlet
        # copies the accumulated density as well, which lets mass pile up in
        # a closed domain.
        rho = float(0.0)
        vx = float(0.0)
        vy = float(0.0)
        vz = float(0.0)
        for q in range(19):
            fn = f[q, ox, oy, oz]
            c = dirs[q]
            rho += fn
            vx += fn * float(c[0])
            vy += fn * float(c[1])
            vz += fn * float(c[2])
        if rho > 0.0:
            vx /= rho
            vy /= rho
            vz /= rho
            speed2 = vx * vx + vy * vy + vz * vz
            for q in range(19):
                c = dirs[q]
                cu = float(c[0]) * vx + float(c[1]) * vy + float(c[2]) * vz
                f[q, cx, cy, cz] = weights[q] * (
                    1.0 + cu / cs2 + 0.5 * cu * cu / (cs2 * cs2) - 0.5 * speed2 / cs2
                )
        else:
            for q in range(19):
                f[q, cx, cy, cz] = f[q, ox, oy, oz]


@wp.kernel
def _force_sum_kernel(
    force: wp.array3d(dtype=wp.vec3),
    total: wp.array1d(dtype=wp.float32),
    ox: int,
    oy: int,
    oz: int,
    offset: int,
):
    x, y, z = wp.tid()
    f = force[x + ox, y + oy, z + oz]
    wp.atomic_add(total, offset + 0, f[0])
    wp.atomic_add(total, offset + 1, f[1])
    wp.atomic_add(total, offset + 2, f[2])


@wp.kernel
def _plane_normal_speed_kernel(
    f: wp.array4d(dtype=wp.float32),
    dirs: wp.array1d(dtype=wp.vec3i),
    axis: int,
    plane: int,
    direction: int,
    total: wp.array1d(dtype=wp.float32),
    index: int,
):
    a, b = wp.tid()
    if axis == 0:
        x = plane
        y = a
        z = b
    elif axis == 1:
        x = a
        y = plane
        z = b
    else:
        x = a
        y = b
        z = plane

    rho = float(0.0)
    ux = float(0.0)
    uy = float(0.0)
    uz = float(0.0)
    for i in range(19):
        fi = f[i, x, y, z]
        c = dirs[i]
        rho += fi
        ux += fi * float(c[0])
        uy += fi * float(c[1])
        uz += fi * float(c[2])
    value = float(0.0)
    if rho > 0.0:
        ux /= rho
        uy /= rho
        uz /= rho
        component = ux if axis == 0 else (uy if axis == 1 else uz)
        value = float(direction) * component
    wp.atomic_add(total, index, value)


@wp.kernel
def _step_kernel(
    f_in: wp.array4d(dtype=wp.float32),
    f_out: wp.array4d(dtype=wp.float32),
    solid: wp.array3d(dtype=wp.uint8),
    dirs: wp.array1d(dtype=wp.vec3i),
    opposite: wp.array1d(dtype=wp.int32),
    weights: wp.array1d(dtype=wp.float32),
    rho_field: wp.array3d(dtype=wp.float32),
    u_field: wp.array3d(dtype=wp.vec3),
    force_field: wp.array3d(dtype=wp.vec3),
    nx: int,
    ny: int,
    nz: int,
    tau: float,
    cs2: float,
    tau_min: float,
    smagorinsky: float,
    gx: float,
    gy: float,
    gz: float,
    body_force_field: wp.array3d(dtype=wp.vec3),
    use_force_field: int,
    per_x: int,
    per_y: int,
    per_z: int,
    spec_x: wp.array1d(dtype=wp.int32),
    spec_y: wp.array1d(dtype=wp.int32),
    spec_z: wp.array1d(dtype=wp.int32),
    wall_x0: int,
    wall_x1: int,
    wall_y0: int,
    wall_y1: int,
    wall_z0: int,
    wall_z1: int,
    gauge_pressure: int,
    wall_velocities: wp.array(dtype=wp.vec3),
):
    x, y, z = wp.tid()
    if solid[x, y, z] != wp.uint8(0):
        rho_field[x, y, z] = 1.0
        u_field[x, y, z] = wp.vec3(0.0, 0.0, 0.0)
        force_field[x, y, z] = wp.vec3(0.0, 0.0, 0.0)
        return

    fx = float(0.0)
    fy = float(0.0)
    fz = float(0.0)
    fl = vec19()

    # --- streaming with half-way bounce-back (into registers) ------------
    for i in range(19):
        c = dirs[i]
        sx = x - c[0]
        sy = y - c[1]
        sz = z - c[2]
        if per_x == 1:
            if sx < 0:
                sx += nx
            if sx >= nx:
                sx -= nx
        if per_y == 1:
            if sy < 0:
                sy += ny
            if sy >= ny:
                sy -= ny
        if per_z == 1:
            if sz < 0:
                sz += nz
            if sz >= nz:
                sz -= nz
        blocked = 0
        solid_hit = 0
        if sx < 0 or sx >= nx or sy < 0 or sy >= ny or sz < 0 or sz >= nz:
            blocked = 1
        if blocked == 0:
            if solid[sx, sy, sz] != wp.uint8(0):
                blocked = 1
                solid_hit = 1
        if blocked == 1:
            if solid_hit == 1:
                bounced = f_in[opposite[i], x, y, z]
                fl[i] = bounced
                # Fluid momentum changes by -2 c (f_bounced - w_i rho_ref),
                # i.e. subtract the rest-state equilibrium population w_i
                # times the reference density (rho=1) from the bounce-back term.
                # This removes the unbalanced ambient pressure cs2*rho acting on
                # walls and gives gauge drag; for a closed body it leaves the net
                # force unchanged (to floating-point precision).
                if gauge_pressure == 1:
                    fx -= 2.0 * float(c[0]) * (bounced - float(weights[i]))
                    fy -= 2.0 * float(c[1]) * (bounced - float(weights[i]))
                    fz -= 2.0 * float(c[2]) * (bounced - float(weights[i]))
                else:
                    fx -= 2.0 * float(c[0]) * bounced
                    fy -= 2.0 * float(c[1]) * bounced
                    fz -= 2.0 * float(c[2]) * bounced
            else:
                # Domain boundary.  No-slip is the historical full
                # bounce-back; free-slip is specular reflection (only the
                # normal velocity component flips), which conserves
                # tangential momentum.  A moving wall bounces back plus the
                # momentum of the wall itself, 2 w_i rho (c_i . u_wall)/cs2,
                # which drives the fluid at the wall speed.  If any violated
                # face is no-slip we use full bounce-back; otherwise the
                # specular maps compose.  The moving wall is a boundary
                # reflection, not a solid, so it never contributes to the
                # body force accumulated in fx/fy/fz.
                ref = i
                bounce = 0
                moving_face = -1
                if sy < 0:
                    if wall_y0 == 0:
                        bounce = 1
                    elif wall_y0 == 2:
                        moving_face = 2
                    else:
                        ref = spec_y[ref]
                elif sy >= ny:
                    if wall_y1 == 0:
                        bounce = 1
                    elif wall_y1 == 2:
                        moving_face = 3
                    else:
                        ref = spec_y[ref]
                if sz < 0:
                    if wall_z0 == 0:
                        bounce = 1
                    elif wall_z0 == 2:
                        moving_face = 4
                    else:
                        ref = spec_z[ref]
                elif sz >= nz:
                    if wall_z1 == 0:
                        bounce = 1
                    elif wall_z1 == 2:
                        moving_face = 5
                    else:
                        ref = spec_z[ref]
                if sx < 0:
                    if wall_x0 == 0:
                        bounce = 1
                    elif wall_x0 == 2:
                        moving_face = 0
                    else:
                        ref = spec_x[ref]
                elif sx >= nx:
                    if wall_x1 == 0:
                        bounce = 1
                    elif wall_x1 == 2:
                        moving_face = 1
                    else:
                        ref = spec_x[ref]
                if moving_face >= 0:
                    # Local density from the pre-collision populations; the
                    # wall correction is 2 w_i rho (c_i . u_wall) / cs2 with
                    # u_wall the moving face's velocity vector.  If several
                    # faces are moving (a corner link), the last one checked
                    # wins; single-moving-wall cases are exact.
                    rho_local = float(0.0)
                    for j in range(19):
                        rho_local += f_in[j, x, y, z]
                    wv = wall_velocities[moving_face]
                    cu_wall = (
                        float(c[0]) * wv[0] + float(c[1]) * wv[1] + float(c[2]) * wv[2]
                    )
                    fl[i] = (
                        f_in[opposite[i], x, y, z]
                        + 2.0 * weights[i] * rho_local * cu_wall / cs2
                    )
                elif bounce == 1:
                    ref = opposite[i]
                    fl[i] = f_in[ref, x, y, z]
                else:
                    fl[i] = f_in[ref, x, y, z]
        else:
            fl[i] = f_in[i, sx, sy, sz]

    # --- moments ----------------------------------------------------------
    rho = float(0.0)
    ux = float(0.0)
    uy = float(0.0)
    uz = float(0.0)
    for i in range(19):
        f = fl[i]
        c = dirs[i]
        rho += f
        ux += f * float(c[0])
        uy += f * float(c[1])
        uz += f * float(c[2])
    inv_rho = 1.0 / rho
    ux *= inv_rho
    uy *= inv_rho
    uz *= inv_rho

    # Pre-compute common subexpressions for CSE optimization
    inv_cs2 = 1.0 / cs2
    inv_cs2_sq = inv_cs2 * inv_cs2
    speed2 = ux * ux + uy * uy + uz * uz

    # Pre-compute all cu values once (CSE)
    cu_vals = vec19()
    for i in range(19):
        c = dirs[i]
        cu_vals[i] = float(c[0]) * ux + float(c[1]) * uy + float(c[2]) * uz

    # --- Smagorinsky eddy viscosity --------------------------------------
    tau_eff = tau
    if smagorinsky > 0.0:
        pxx = float(0.0)
        pyy = float(0.0)
        pzz = float(0.0)
        pxy = float(0.0)
        pxz = float(0.0)
        pyz = float(0.0)
        for i in range(19):
            c = dirs[i]
            cu = cu_vals[i]
            cu_sq = cu * cu
            w = weights[i] * rho
            feq = w * (1.0 + cu * inv_cs2 + 0.5 * cu_sq * inv_cs2_sq - 0.5 * speed2 * inv_cs2)
            ne = fl[i] - feq
            cx = float(c[0])
            cy = float(c[1])
            cz = float(c[2])
            cxx = cx * cx
            cyy = cy * cy
            czz = cz * cz
            cxy = cx * cy
            cxz = cx * cz
            cyz = cy * cz
            pxx += cxx * ne
            pyy += cyy * ne
            pzz += czz * ne
            pxy += cxy * ne
            pxz += cxz * ne
            pyz += cyz * ne
        pxx2 = pxx * pxx
        pyy2 = pyy * pyy
        pzz2 = pzz * pzz
        pxy2 = pxy * pxy
        pxz2 = pxz * pxz
        pyz2 = pyz * pyz
        pi_norm = wp.sqrt(pxx2 + pyy2 + pzz2 + 2.0 * (pxy2 + pxz2 + pyz2))
        smag_const = 18.0 * wp.sqrt(2.0) * smagorinsky * smagorinsky
        disc = tau * tau + smag_const * pi_norm * inv_rho
        tau_eff = 0.5 * (tau + wp.sqrt(disc))
        if tau_eff < tau_min:
            tau_eff = tau_min

    # --- Guo-forced BGK collision ----------------------------------------
    # A spatially varying body force (used by the method of manufactured
    # solutions) overrides the uniform one; the scalar path stays allocation-
    # free for the common case.
    bgx = gx
    bgy = gy
    bgz = gz
    if use_force_field == 1:
        bv = body_force_field[x, y, z]
        bgx = bv[0]
        bgy = bv[1]
        bgz = bv[2]
    inv_2rho = 0.5 * inv_rho
    uxe = ux + bgx * inv_2rho
    uye = uy + bgy * inv_2rho
    uze = uz + bgz * inv_2rho
    speed2_e = uxe * uxe + uye * uye + uze * uze
    source_scale = 1.0 - 0.5 / tau_eff
    half_speed2_e = 0.5 * speed2_e
    for i in range(19):
        c = dirs[i]
        f = fl[i]
        cx = float(c[0])
        cy = float(c[1])
        cz = float(c[2])
        cue = cx * uxe + cy * uye + cz * uze
        cue_sq = cue * cue
        w = weights[i] * rho
        feq = w * (1.0 + cue * inv_cs2 + 0.5 * cue_sq * inv_cs2_sq - half_speed2_e * inv_cs2)
        cu = cu_vals[i]
        cg = cx * bgx + cy * bgy + cz * bgz
        src = source_scale * weights[i] * (((cx - ux) * bgx + (cy - uy) * bgy + (cz - uz) * bgz) * inv_cs2 + cu * cg * inv_cs2_sq)
        f_out[i, x, y, z] = f - (f - feq) / tau_eff + src

    rho_field[x, y, z] = rho
    u_field[x, y, z] = wp.vec3(ux, uy, uz)
    force_field[x, y, z] = wp.vec3(fx, fy, fz)


class LbmSolver:
    """A D3Q19 solver over a fixed grid and solid mask.

    ``solid`` is a boolean array shaped like ``config.shape``; the solver keeps
    its own device copy, so the caller may reuse the array.  All public arrays
    are returned as NumPy copies.
    """

    def __init__(self, config: LbmConfig, solid: np.ndarray | None = None) -> None:
        _ensure_warp()
        self.config = config
        self.device = config.device if config.device else pick_device()
        self.steps = 0

        nx, ny, nz = config.shape
        mask = np.zeros(config.shape, dtype=np.uint8)
        if solid is not None:
            mask = np.ascontiguousarray(np.asarray(solid, dtype=bool)).astype(np.uint8)
            if mask.shape != config.shape:
                raise ValueError(f"solid mask {mask.shape} does not match grid {config.shape}")

        self._dirs = wp.array(DIRECTIONS, dtype=wp.vec3i, device=self.device)
        self._opposite = wp.array(OPPOSITE, dtype=wp.int32, device=self.device)
        self._weights = wp.array(WEIGHTS, dtype=wp.float32, device=self.device)
        # Specular maps: direction index after reflecting one coordinate.
        # D3Q19 is closed under these reflections, so every entry exists.
        by_direction = {tuple(int(v) for v in d): i for i, d in enumerate(DIRECTIONS)}
        self._spec_x = self._specular_map(by_direction, 0)
        self._spec_y = self._specular_map(by_direction, 1)
        self._spec_z = self._specular_map(by_direction, 2)
        # Per-face wall velocity vectors (lattice units), indexed by
        # FACE_INDEX.  Only "moving" walls use them; the rest are zero.
        wall_vel = np.zeros((6, 3), dtype=np.float32)
        for face in WALL_FACES:
            bc = config._face_bcs[face]
            if bc.kind == BC_WALL_MOVING:
                wall_vel[FACE_INDEX[face]] = bc.velocity
        self._wall_velocities = wp.array(wall_vel, dtype=wp.vec3, device=self.device)
        # Per-face role for edge/corner precedence in the BC kernel:
        #   0 = inactive (axis is periodic; the seam is not a boundary),
        #   1 = wall (wins over any inlet/outlet on a shared edge),
        #   2 = inlet/outlet (earliest in WALL_FACES order wins an edge).
        face_role = np.zeros(6, dtype=np.int32)
        for face in WALL_FACES:
            if config.periodic[FACE_AXIS[face]]:
                face_role[FACE_INDEX[face]] = 0
            elif config._face_bcs[face].kind <= BC_WALL_MOVING:
                face_role[FACE_INDEX[face]] = 1
            else:
                face_role[FACE_INDEX[face]] = 2
        self._face_role = wp.array(face_role, dtype=wp.int32, device=self.device)
        # Spatially varying body force (method of manufactured solutions).
        # The scalar path keeps a zero array so the kernel signature is fixed.
        if config.body_force_field is not None:
            self._body_force_field = wp.array(
                np.ascontiguousarray(config.body_force_field, dtype=np.float32),
                dtype=wp.vec3,
                device=self.device,
            )
            self._use_force_field = 1
        else:
            self._body_force_field = wp.zeros(config.shape, dtype=wp.vec3, device=self.device)
            self._use_force_field = 0
        self.solid = wp.array(mask, dtype=wp.uint8, device=self.device)
        self._solid_cells = int(mask.sum())
        self._fluid = mask == 0

        # Refuse solids that touch an inlet/outlet plane unless the caller
        # opted in.  The BC kernel overwrites those cells, so any body force
        # measured there would be fictitious.
        if not config.allow_solid_on_boundary:
            self._reject_solids_on_io(mask)

        # The per-cell force is nonzero only in fluid cells adjacent to a
        # solid, so the reduction can launch over the solid bounding box
        # padded by one cell instead of the whole grid.
        self._force_box: tuple[int, int, int, int, int, int] | None = None
        if self._solid_cells:
            idx = np.argwhere(mask.astype(bool))
            lo = np.maximum(idx.min(axis=0) - 1, 0)
            hi = np.minimum(idx.max(axis=0) + 2, np.asarray(config.shape))
            dims = hi - lo
            if int(dims.min()) > 0:
                self._force_box = (
                    int(lo[0]), int(lo[1]), int(lo[2]),
                    int(dims[0]), int(dims[1]), int(dims[2]),
                )

        # SoA: population index first, z fastest.
        self.f = wp.zeros((19, nx, ny, nz), dtype=wp.float32, device=self.device)
        self.f_new = wp.zeros((19, nx, ny, nz), dtype=wp.float32, device=self.device)
        self.rho = wp.zeros((nx, ny, nz), dtype=wp.float32, device=self.device)
        self.u = wp.zeros((nx, ny, nz), dtype=wp.vec3, device=self.device)
        self.force = wp.zeros((nx, ny, nz), dtype=wp.vec3, device=self.device)
        self._force_total = wp.zeros(3, dtype=wp.float32, device=self.device)
        self._plane_total = wp.zeros(1, dtype=wp.float32, device=self.device)
        # One buffer for the batched per-sample readback: force (3) + two
        # probe planes (2).  A single .numpy() call syncs once per sample
        # instead of three times.
        self._sample_buf = wp.zeros(5, dtype=wp.float32, device=self.device)
        self.step_profile: dict[str, float] = defaultdict(float)

        self.initialize()

    def _specular_map(self, by_direction: dict[tuple[int, ...], int], axis: int):
        """Population index after reflecting the given coordinate axis."""
        mapped = []
        for d in DIRECTIONS:
            c = [int(v) for v in d]
            c[axis] = -c[axis]
            mapped.append(by_direction[tuple(c)])
        return wp.array(np.asarray(mapped, dtype=np.int32), dtype=wp.int32, device=self.device)

    def _reject_solids_on_io(self, mask: np.ndarray) -> None:
        """Raise if a body floating in the cross-section touches an I/O plane.

        Channel side walls (and periodic-seam solids) legitimately meet the
        inlet/outlet planes: they touch the edge of the plane's cross-section.
        The dangerous case is a *body* in the stream that is clipped by the
        plane.  We distinguish them by connectivity: solid cells on the plane
        that are connected to the plane's perimeter through solid cells are
        walls; any solid island not connected to the perimeter is a clipped
        body and is rejected.
        """
        offenders: list[str] = []
        for face in WALL_FACES:
            bc = self.config._face_bcs[face]
            if bc.kind < BC_INLET:
                continue  # a wall face is allowed to carry solid cells
            axis = FACE_AXIS[face]
            side = FACE_SIDE[face]
            plane_index = 0 if side == 0 else self.config.shape[axis] - 1
            plane = np.take(mask.astype(bool), plane_index, axis=axis)
            if self._has_interior_solid_island(plane):
                offenders.append(face)
        if offenders:
            raise ValueError(
                "solid mask has a body floating in the cross-section on "
                f"inlet/outlet face(s) {', '.join(offenders)}; the boundary "
                "condition overwrites those cells and any measured force would "
                "be fictitious. Move the body inboard or set "
                "allow_solid_on_boundary=True if this is deliberate."
            )

    @staticmethod
    def _has_interior_solid_island(plane: np.ndarray) -> bool:
        """True if a 2-D solid mask has solid not connected to its perimeter."""
        if plane.ndim != 2 or not plane.any():
            return False
        reachable = np.zeros_like(plane, dtype=bool)
        # Seed from every edge that carries solid.
        reachable[0, :] = plane[0, :]
        reachable[-1, :] = plane[-1, :]
        reachable[:, 0] = plane[:, 0]
        reachable[:, -1] = plane[:, -1]
        # Flood through solid cells until the reachable set stops growing.
        while True:
            grown = reachable.copy()
            grown[1:, :] |= reachable[:-1, :]
            grown[:-1, :] |= reachable[1:, :]
            grown[:, 1:] |= reachable[:, :-1]
            grown[:, :-1] |= reachable[:, 1:]
            grown &= plane
            if np.array_equal(grown, reachable):
                break
            reachable = grown
        return bool((plane & ~reachable).any())

    # -- state -------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int, int]:
        return self.config.shape

    @property
    def cell_count(self) -> int:
        return int(np.prod(self.config.shape))

    @property
    def fluid_cells(self) -> int:
        return self.cell_count - self._solid_cells

    def initialize(self, ux: float = 0.0, uy: float = 0.0, uz: float = 0.0) -> None:
        """Fill the domain with a uniform equilibrium at rest by default."""
        wp.launch(
            _init_kernel,
            dim=self.shape,
            inputs=[self.f, self.solid, self._dirs, self._weights, self.rho, self.u, ux, uy, uz, CS2],
            device=self.device,
        )
        self.steps = 0

    def step(self) -> None:
        cfg = self.config
        gx, gy, gz = cfg.body_force
        t0 = time.perf_counter() if _PROFILE else 0.0
        wp.launch(
            _step_kernel,
            dim=self.shape,
            inputs=[
                self.f,
                self.f_new,
                self.solid,
                self._dirs,
                self._opposite,
                self._weights,
                self.rho,
                self.u,
                self.force,
                cfg.shape[0],
                cfg.shape[1],
                cfg.shape[2],
                cfg.tau,
                CS2,
                TAU_MIN,
                cfg.smagorinsky,
                gx,
                gy,
                gz,
                self._body_force_field,
                self._use_force_field,
                1 if cfg.periodic[0] else 0,
                1 if cfg.periodic[1] else 0,
                1 if cfg.periodic[2] else 0,
                self._spec_x,
                self._spec_y,
                self._spec_z,
                *cfg._wall_codes,
                cfg.gauge_pressure,
                self._wall_velocities,
            ],
            device=self.device,
            block_dim=cfg.block_dim,
        )
        # Apply inlet/outlet boundary conditions on every face that has one.
        # Each face is independent, so any combination of inlets and outlets
        # on different faces (with any velocity vector) is supported.
        if cfg._bc_faces:
            nx, ny, nz = cfg.shape
            for face in cfg._bc_faces:
                bc = cfg._face_bcs[face]
                axis = FACE_AXIS[face]
                side = FACE_SIDE[face]
                if axis == 0:
                    dim = (ny, nz)
                elif axis == 1:
                    dim = (nx, nz)
                else:
                    dim = (nx, ny)
                iux, iuy, iuz = bc.velocity
                wp.launch(
                    _bc_kernel,
                    dim=dim,
                    inputs=[
                        self.f_new,
                        self.solid,
                        self._dirs,
                        self._weights,
                        nx,
                        ny,
                        nz,
                        axis,
                        side,
                        FACE_INDEX[face],
                        bc.kind,
                        self._face_role,
                        iux,
                        iuy,
                        iuz,
                        CS2,
                    ],
                    device=self.device,
                )
        self.f, self.f_new = self.f_new, self.f
        self.steps += 1
        if _PROFILE:
            self.step_profile["launch"] += time.perf_counter() - t0
            t0 = time.perf_counter()
        # Stability is checked every VALIDATE_EVERY steps, not every step:
        # the check copies the whole rho/u fields back to the host, which
        # costs ~140 MB of PCIe traffic per call and was the dominant
        # per-step cost (the CPU, not the GPU, was the bottleneck).
        if self.steps % VALIDATE_EVERY == 0:
            self.validate()
        if _PROFILE:
            self.step_profile["validate"] += time.perf_counter() - t0

    def validate(self) -> None:
        """Raise if the current state is non-finite or has non-positive rho.

        Reads the full fields back to the host, so callers should invoke it
        sparingly (the solver does so every ``VALIDATE_EVERY`` steps).
        """
        rho = self.rho.numpy()
        invalid = (~np.isfinite(rho)) | (rho <= 0.0)
        if invalid.any():
            cell = tuple(int(v) for v in np.argwhere(invalid)[0])
            value = float(rho[cell])
            hint = (
                " The moving floor can be unstable for floor-mounted bodies; "
                "retry with the default free-slip floor (omit --moving-floor)."
                if 2 in self.config._wall_codes
                else ""
            )
            raise RuntimeError(
                f"invalid density at step {self.steps}, cell {cell}: rho={value}. "
                f"The run is numerically unstable; lower --u-lattice, raise "
                f"--tau, or coarsen the grid.{hint}"
            )
        velocity = self.u.numpy()
        invalid_velocity = ~np.isfinite(velocity).all(axis=-1)
        if invalid_velocity.any():
            cell = tuple(int(v) for v in np.argwhere(invalid_velocity)[0])
            raise RuntimeError(
                f"non-finite velocity at step {self.steps}, cell {cell}: "
                f"u={velocity[cell].tolist()}"
            )

    def run(self, steps: int) -> None:
        for _ in range(int(steps)):
            self.step()

    # -- checkpoint / restart ----------------------------------------------
    def _checkpoint_tag(self) -> str:
        """A short hash of the config+solid so a checkpoint cannot be
        resumed into a different problem."""
        import hashlib

        payload = repr(
            (
                self.config.shape,
                self.config.tau,
                self.config.smagorinsky,
                self.config.body_force,
                self.config.periodic,
                self.config._wall_codes,
                self.config.gauge_pressure,
                self.config._bc_faces,
                tuple(
                    (face, self.config._face_bcs[face].kind, self.config._face_bcs[face].velocity)
                    for face in self.config._bc_faces
                ),
                self.solid.numpy().tobytes(),
            )
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def save_checkpoint(self, path: str | Path) -> None:
        """Write the populations and step count to ``path`` (.npz).

        Only ``f`` and ``steps`` are needed: ``f_new`` is scratch, and the
        macro fields ``rho``/``u``/``force`` are recomputed by the next step.
        The dye field is *not* checkpointed; a resumed run restarts dye from
        zero (documented limitation — dye is a visual aid, not physics).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # .numpy() synchronises the device, so the array is the true state.
        np.savez(
            path,
            f=self.f.numpy(),
            steps=np.int64(self.steps),
            tag=np.str_(self._checkpoint_tag()),
        )

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore populations and step count from a checkpoint.

        Raises ``ValueError`` when the checkpoint was written for a different
        grid, solid mask, or boundary configuration.
        """
        path = Path(path)
        data = np.load(path, allow_pickle=False)
        f = data["f"]
        steps = int(data["steps"])
        tag = str(data["tag"])
        if f.shape != self.f.shape:
            raise ValueError(
                f"checkpoint shape {f.shape} does not match solver shape {self.f.shape}"
            )
        expected = self._checkpoint_tag()
        if tag != expected:
            raise ValueError(
                f"checkpoint {path} does not match this solver "
                f"(tag {tag} != {expected}); the grid, solid, or BCs differ"
            )
        self.f = wp.array(f, dtype=wp.float32, device=self.device)
        self.f_new = wp.zeros_like(self.f)
        self.steps = steps

    # -- readback ----------------------------------------------------------
    def velocity(self) -> np.ndarray:
        """Fluid velocity as ``(nx, ny, nz, 3)`` float32."""
        return self.u.numpy()

    def density(self) -> np.ndarray:
        return self.rho.numpy()

    def wall_force(self) -> np.ndarray:
        """Momentum handed to the solid as ``(nx, ny, nz, 3)`` float32."""
        return self.force.numpy()

    def total_wall_force(self) -> np.ndarray:
        """Sum the per-cell force on the GPU, then copy three floats back.

        The reduction launches only over the solid bounding box (padded by
        one cell): force is accumulated exclusively on links that hit a
        solid, so every cell outside that box contributes exactly zero.
        """
        self._force_total.zero_()
        if self._force_box is not None:
            ox, oy, oz, dx, dy, dz = self._force_box
            wp.launch(
                _force_sum_kernel,
                dim=(dx, dy, dz),
                inputs=[self.force, self._force_total, ox, oy, oz, 0],
                device=self.device,
            )
        return self._force_total.numpy().astype(np.float64)

    def total_wall_force_exact(self) -> np.ndarray:
        """Deterministic float64 drag: host reduction of the per-cell force.

        :meth:`total_wall_force` uses a GPU atomic reduction, whose summation
        order (and therefore the last bits of the result) can vary run to run.
        This path copies the per-cell force once and sums it in a fixed order
        in float64, so repeated calls are bit-identical.  Use it when a force
        value must be reproducible; use the atomic path when throughput
        matters more than the last few bits.
        """
        force = self.force.numpy()
        if self._force_box is not None:
            ox, oy, oz, dx, dy, dz = self._force_box
            force = force[ox : ox + dx, oy : oy + dy, oz : oz + dz]
        return force.sum(axis=(0, 1, 2), dtype=np.float64)

    def plane_speed(self, x: int) -> float:
        """Mean streamwise velocity over a y-z plane (x flow convention).

        Kept for the legacy x-flow path; general callers use
        :meth:`plane_normal_speed`.  The reduction runs on the GPU so only one
        float comes back.
        """
        return self.plane_normal_speed(0, x, 1)

    def sample(self, x1: int, x2: int) -> np.ndarray:
        """Force and two probe-plane streamwise speeds in one GPU->CPU sync.

        Legacy x-flow entry point; general callers use :meth:`sample_axis`.
        Returns ``[fx, fy, fz, speed(x1), speed(x2)]`` as float64.
        """
        return self.sample_axis(0, x1, x2)

    def plane_normal_speed(self, axis: int, plane: int, direction: int = 1) -> float:
        """Mean normal velocity over a plane, signed by the flow direction."""
        axis = int(axis)
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2")
        if direction not in (-1, 1):
            raise ValueError("direction must be +1 or -1")
        nx, ny, nz = self.shape
        dims = (nx, ny, nz)
        other = [i for i in range(3) if i != axis]
        plane = int(np.clip(plane, 0, dims[axis] - 1))
        self._plane_total.zero_()
        wp.launch(
            _plane_normal_speed_kernel,
            dim=(dims[other[0]], dims[other[1]]),
            inputs=[self.f, self._dirs, axis, plane, direction, self._plane_total, 0],
            device=self.device,
        )
        return float(self._plane_total.numpy()[0]) / float(dims[other[0]] * dims[other[1]])

    def plane_speed_axis(self, axis: int, plane: int, direction: int = 1) -> float:
        """Alias for :meth:`plane_normal_speed` (axis-generic probe)."""
        return self.plane_normal_speed(axis, plane, direction)

    def sample_axis(
        self,
        axis: int,
        p1: int,
        p2: int,
        direction: int = 1,
    ) -> np.ndarray:
        """Like :meth:`sample`, but probes planes normal to ``axis``.

        ``direction`` makes the reported normal speed positive for flow that
        travels along the frame's direction.
        """
        axis = int(axis)
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2")
        if direction not in (-1, 1):
            raise ValueError("direction must be +1 or -1")
        nx, ny, nz = self.shape
        dims = (nx, ny, nz)
        other = [i for i in range(3) if i != axis]
        plane_area = float(dims[other[0]] * dims[other[1]])
        self._sample_buf.zero_()
        if self._force_box is not None:
            ox, oy, oz, dx, dy, dz = self._force_box
            wp.launch(
                _force_sum_kernel,
                dim=(dx, dy, dz),
                inputs=[self.force, self._sample_buf, ox, oy, oz, 0],
                device=self.device,
            )
        for index, plane in ((3, p1), (4, p2)):
            pp = int(np.clip(plane, 0, dims[axis] - 1))
            wp.launch(
                _plane_normal_speed_kernel,
                dim=(dims[other[0]], dims[other[1]]),
                inputs=[
                    self.f,
                    self._dirs,
                    axis,
                    pp,
                    direction,
                    self._sample_buf,
                    index,
                ],
                device=self.device,
            )
        out = self._sample_buf.numpy().astype(np.float64)
        out[3] /= plane_area
        out[4] /= plane_area
        return out

    def total_mass(self) -> float:
        """Sum of density over fluid cells, rebuilt from the populations.

        Collision and periodic streaming conserve mass exactly (up to
        floating point), so this is the quantity to watch for a leak.  It is
        rebuilt from ``f`` rather than the cached macro field so it reflects
        the state after the last step, including any boundary writes.
        """
        density = self.f.numpy().sum(axis=0)
        return float(density[self._fluid].sum(dtype=np.float64))

    def total_momentum(self) -> np.ndarray:
        """Total momentum ``sum f_i c_i`` over fluid cells, as a float64 3-vector.

        This is the discrete momentum the collision operator conserves.  In a
        closed (all-periodic) domain with no forcing it is constant to
        floating-point precision; in a forced channel its steady value records
        the balance between the injected momentum and the wall drag.
        """
        populations = self.f.numpy().astype(np.float64)
        momentum_density = np.tensordot(
            DIRECTIONS.astype(np.float64), populations, axes=([0], [0])
        )
        return momentum_density[:, self._fluid].sum(axis=1, dtype=np.float64)

    def max_speed(self) -> float:
        values = self.u.numpy()
        return float(np.sqrt((values * values).sum(axis=-1)).max())

    def fluid_density_variation(self) -> float:
        """``(max - min) / mean`` of density over fluid cells, rebuilt from ``f``.

        The cached macro fields are deliberately left alone at imposed
        boundaries: an inlet writes an equilibrium at the prescribed velocity
        and an outlet may reset the density, but the cached ``rho``/``u`` were
        computed before that write.  Measuring the validity envelope from them
        would therefore report the boundary artifact (``rho`` swinging between
        the inlet and outlet values) instead of the interior flow.  Rebuilding
        the moment from ``f`` reads the state that is actually being advanced.
        """
        populations = self.f.numpy().astype(np.float64)
        density = populations.sum(axis=0)
        rho_fluid = density[self._fluid]
        if rho_fluid.size == 0:
            return float("inf")
        mean = float(rho_fluid.mean())
        if mean <= 0.0:
            return float("inf")
        return (float(rho_fluid.max()) - float(rho_fluid.min())) / mean

    def fluid_peak_speed(self) -> float:
        """Peak ``|u|`` over fluid cells, rebuilt from the populations."""
        populations = self.f.numpy().astype(np.float64)
        density = populations.sum(axis=0)
        momentum = np.tensordot(DIRECTIONS.astype(np.float64), populations, axes=([0], [0]))
        speed = np.sqrt((momentum * momentum).sum(axis=0)) / np.maximum(density, 1e-30)
        peaks = speed[self._fluid]
        if peaks.size == 0:
            return float("inf")
        return float(peaks.max())
