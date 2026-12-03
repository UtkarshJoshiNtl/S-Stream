"""General low-Reynolds-number LBM run loop and case builders.

This is the solver-native entry point for the composable spec layer
(:mod:`sstream.spec`).  It is deliberately separate from the wind-tunnel
pipeline (:mod:`sstream.pipeline`): here the domain, boundaries, solid, and
driver are all user-specified, and the flow direction is not tied to any
axis.

Boundary-condition velocities and body forces are in *lattice units*.  The
characteristic lattice speed ``u_lattice`` is chosen by the caller (default
0.05); set inlet speeds to the same value for a flow that matches
``fluid.speed``.  :class:`LatticeUnits` converts the physical fluid
properties to the relaxation time ``tau``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .lbm import LbmConfig, LbmSolver, pick_device
from .lattice import LatticeUnits, TAU_MIN
from .spec import (
    BodyForce,
    Box,
    Domain,
    Fluid,
    Inlet,
    Outlet,
    Periodic,
    Wall,
    domain_to_lbm_config,
    solid_mask,
)


@dataclass
class RunResult:
    """Fields and metadata from a general-domain solve."""

    domain: Domain
    fluid: Fluid
    units: LatticeUnits
    solid: np.ndarray
    velocity: np.ndarray
    density: np.ndarray
    force: np.ndarray
    total_force: np.ndarray
    steps: int
    elapsed: float
    device: str
    tau: float
    u_lattice: float
    warnings: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.solid.shape

    @property
    def fluid_cells(self) -> int:
        return int((~self.solid).sum())


def run(
    domain: Domain,
    fluid: Fluid,
    *,
    steps: int,
    u_lattice: float = 0.05,
    smagorinsky: float = 0.0,
    tau: float | None = None,
    min_tau: float = TAU_MIN,
    device: str | None = None,
    initial_velocity: tuple[float, float, float] | None = None,
    progress=None,
) -> RunResult:
    """Solve a :class:`Domain` for ``steps`` lattice steps.

    ``tau`` is computed from the fluid's physical viscosity and the grid
    spacing unless given explicitly.  ``u_lattice`` is the characteristic
    lattice speed used for the unit conversion; inlet velocities in the
    domain should be set to the same magnitude (lattice units).
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    box: Box = domain.shape
    dx = box.cell_size

    if tau is None:
        units = LatticeUnits.from_physical(
            fluid.speed,
            fluid.kinematic_viscosity,
            dx,
            u_lattice=u_lattice,
            smagorinsky=smagorinsky,
            min_tau=min_tau,
        )
        tau_eff = units.tau
    else:
        dt = u_lattice * dx / fluid.speed
        units = LatticeUnits(dx=dx, dt=dt, u_lattice=u_lattice, tau=tau, smagorinsky=smagorinsky)
        tau_eff = tau

    dev = device if device else pick_device()
    config = domain_to_lbm_config(
        domain, tau=tau_eff, smagorinsky=smagorinsky, device=dev
    )

    warnings: list[str] = []
    if domain.solid is None:
        solid = np.zeros(config.shape, dtype=bool)
    else:
        solid = solid_mask(domain.solid, box)

    solver = LbmSolver(config, solid)
    if initial_velocity is not None:
        solver.initialize(*initial_velocity)
    else:
        solver.initialize()

    report = progress or (lambda _pct, _msg: None)
    clock = time.perf_counter()
    for step in range(1, steps + 1):
        solver.step()
        if step % max(1, steps // 20) == 0:
            report(int(100 * step / steps), f"step {step}/{steps}")
    elapsed = time.perf_counter() - clock

    velocity = solver.velocity()
    density = solver.density()
    force = solver.wall_force()
    total_force = solver.total_wall_force()

    if units.viscosity_clamped:
        warnings.append(
            "Viscosity was clamped to the tau floor; the effective Reynolds "
            "number is lower than the physical one."
        )
    if not np.isfinite(velocity).all():
        warnings.append("Solution went non-finite; check stability (lower u_lattice or raise tau).")

    return RunResult(
        domain=domain,
        fluid=fluid,
        units=units,
        solid=solid,
        velocity=velocity,
        density=density,
        force=force,
        total_force=total_force,
        steps=steps,
        elapsed=elapsed,
        device=solver.device,
        tau=tau_eff,
        u_lattice=u_lattice,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------
def channel(
    length: float = 0.2,
    width: float = 0.05,
    height: float = 0.02,
    cells_streamwise: int = 64,
    flow_axis: str = "y",
    speed: float = 0.05,
    plates: bool = True,
) -> Domain:
    """A straight channel with an inlet and outlet on opposite faces.

    ``flow_axis`` is ``x``, ``y``, or ``z``.  The two faces perpendicular to
    the flow axis are inlet/outlet; the remaining faces are walls (or
    periodic in x for a fully-developed channel).  ``plates`` adds no-slip
    walls on the two faces parallel to the flow (a duct); False leaves them
    as walls too but is kept for API symmetry.
    """
    box = Box(length=length, width=width, height=height, cells_streamwise=cells_streamwise)
    axis = flow_axis.lower()
    if axis == "x":
        inlet_face, outlet_face = "xmin", "xmax"
        side_faces = ["ymin", "ymax", "zmin", "zmax"]
    elif axis == "y":
        inlet_face, outlet_face = "ymin", "ymax"
        side_faces = ["xmin", "xmax", "zmin", "zmax"]
    elif axis == "z":
        inlet_face, outlet_face = "zmin", "zmax"
        side_faces = ["xmin", "xmax", "ymin", "ymax"]
    else:
        raise ValueError("flow_axis must be x, y, or z")

    boundaries: dict = {
        inlet_face: Inlet.into(inlet_face, speed),
        outlet_face: Outlet(mode="fixed_density"),
    }
    for face in side_faces:
        boundaries[face] = Wall(kind="no_slip")
    # Periodic along the two transverse directions for a fully-developed duct.
    transverse = [f for f in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax") if f not in (inlet_face, outlet_face)]
    # Make the two faces parallel to flow periodic where sensible: keep it
    # simple and make all side faces no-slip walls (a duct).  Users can
    # override by editing domain.boundaries.
    return Domain(shape=box, boundaries=boundaries)


def cavity(
    size: float = 0.05,
    cells_streamwise: int = 64,
    lid_speed: float = 0.05,
    lid_face: str = "zmax",
) -> Domain:
    """A lid-driven cavity: all walls no-slip except one moving lid.

    ``lid_face`` is the face that moves (default ``zmax``, the top).  The lid
    velocity is tangential to that face.
    """
    box = Box(length=size, width=size, height=size, cells_streamwise=cells_streamwise)
    # Lid velocity is tangential to the lid face.
    tangential = {
        "zmax": (lid_speed, 0.0, 0.0),
        "zmin": (lid_speed, 0.0, 0.0),
        "ymax": (0.0, 0.0, lid_speed),
        "ymin": (0.0, 0.0, lid_speed),
        "xmax": (0.0, lid_speed, 0.0),
        "xmin": (0.0, lid_speed, 0.0),
    }
    boundaries = {face: Wall(kind="no_slip") for face in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}
    boundaries[lid_face] = Wall(kind="moving", velocity=tangential[lid_face])
    return Domain(shape=box, boundaries=boundaries)


def porous(
    length: float = 0.1,
    width: float = 0.05,
    height: float = 0.02,
    cells_streamwise: int = 64,
    porosity: float = 0.7,
    flow_axis: str = "x",
    speed: float = 0.05,
    seed: int = 0,
) -> Domain:
    """Flow through a random porous medium (sphere obstacles)."""
    from .spec import ProceduralSolid

    box = Box(length=length, width=width, height=height, cells_streamwise=cells_streamwise)
    axis = flow_axis.lower()
    if axis == "x":
        inlet_face, outlet_face = "xmin", "xmax"
    elif axis == "y":
        inlet_face, outlet_face = "ymin", "ymax"
    else:
        inlet_face, outlet_face = "zmin", "zmax"
    boundaries = {
        inlet_face: Inlet.into(inlet_face, speed),
        outlet_face: Outlet(mode="fixed_density"),
    }
    for face in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
        if face not in (inlet_face, outlet_face):
            boundaries[face] = Wall(kind="no_slip")
    solid = ProceduralSolid("porous", {"porosity": porosity, "seed": seed, "obstacles": 300})
    return Domain(shape=box, boundaries=boundaries, solid=solid)


__all__ = [
    "RunResult",
    "run",
    "channel",
    "cavity",
    "porous",
]
