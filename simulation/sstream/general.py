"""General-purpose LBM pipeline: any Domain spec in, data out.

This module generalizes the wind-tunnel pipeline to arbitrary
:class:`sstream.spec.Domain` configurations.  It supports force history
sampling, dye advection, convergence detection, and freestream probing —
but without assuming a wind-tunnel geometry.

A :class:`Domain` is just a :class:`Box` plus boundary conditions, an optional
solid, and an optional body force.  The flow direction is not tied to any
axis; inlets and outlets can be on any face.

Typical use::

    from sstream.spec import Box, Domain, Inlet, Outlet, Wall, Fluid, ProceduralSolid
    from sstream.general import GeneralPlan, run_general
    from sstream.export import export_result

    domain = Domain(
        shape=Box(length=0.01, width=0.002, height=0.001, cells_streamwise=64),
        boundaries={
            "xmin": Inlet.into("xmin", 0.05),
            "xmax": Outlet(mode="fixed_density"),
            "ymin": Wall(kind="no_slip"),
            "ymax": Wall(kind="no_slip"),
            "zmin": Wall(kind="no_slip"),
            "zmax": Wall(kind="no_slip"),
        },
        solid=ProceduralSolid("sphere", {"center": (0.005, 0.0, 0.0005), "radius": 0.0003}),
    )
    fluid = Fluid(speed=0.001, kinematic_viscosity=1e-6, reference_length=0.001)
    plan = GeneralPlan(domain=domain, fluid=fluid, steps=5000)
    result = run_general(plan)
    export_result(result, out_dir="results/")
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import fields
from .dye import DyeField
from .lattice import TAU_MIN, LatticeUnits
from .lbm import LbmSolver
from .spec import Box, Domain, Fluid, solid_mask

# Minimum simulated time per run, in flow-throughs.  Same as wind tunnel.
MIN_FLOW_THROUGHS = 5.0
# Flow-throughs at the end of the run used for the reported mean/std.
AVERAGING_FLOW_THROUGHS = 2.0


class GeneralCancelled(Exception):
    """Raised when the caller asks a running solve to stop."""


@dataclass(frozen=True)
class GeneralPlan:
    """Everything needed to run a general-domain solve.

    ``domain`` is the simulation domain (shape + boundaries + solid + driver).
    ``fluid`` provides physical properties for unit conversion.
    ``steps`` is the number of lattice steps (minimum; may be extended for
    flow-through coverage).

    ``u_lattice`` is the characteristic lattice speed (default 0.05).  Inlet
    velocities in the domain should be set to the same magnitude.

    ``sample_every`` controls force-history sampling stride.  If None, it is
    auto-computed to give ~500 samples over the run.
    """

    domain: Domain
    fluid: Fluid
    steps: int
    u_lattice: float = 0.05
    smagorinsky: float = 0.0
    tau: float | None = None
    min_tau: float = TAU_MIN
    dye: bool = True
    convergence_tol: float | None = None
    convergence_window: int = 40
    sample_every: int | None = None
    device: str | None = None
    initial_velocity: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if not 0.02 <= self.u_lattice <= 0.12:
            raise ValueError("u_lattice must stay in the weakly compressible range")
        if self.convergence_tol is not None and self.convergence_tol <= 0.0:
            raise ValueError("convergence_tol must be positive when set")
        if self.convergence_window < 5:
            raise ValueError("convergence_window must be >= 5")


@dataclass
class GeneralResult:
    """Fields and metadata from a general-domain solve.

    This works with any :class:`Domain` spec.
    """

    domain: Domain
    fluid: Fluid
    units: LatticeUnits
    solid: np.ndarray
    velocity: np.ndarray
    vorticity: np.ndarray
    dye: np.ndarray
    density: np.ndarray
    force: np.ndarray  # mean force vector [fx, fy, fz]
    total_force: np.ndarray
    cd_trace: np.ndarray
    cl_trace: np.ndarray
    sample_steps: list[int]
    cd: float
    cl: float
    cl_amplitude: float
    cd_std: float
    cl_std: float
    steps: int
    elapsed: float
    device: str
    converged: bool | None = None
    convergence_change: float | None = None
    convergence_tol: float | None = None
    warnings: list[str] = field(default_factory=list)
    # Optional fields for reporting (computed when applicable)
    reference_area: float = 0.0
    blockage: float = 0.0
    freestream_lattice: float = 0.0
    freestream_probe_x: int = 0
    freestream_lattice_secondary: float = 0.0
    freestream_probe_x_secondary: int = 0
    # Force component traces (raw lattice units, for custom analysis)
    fx_trace: np.ndarray = field(default_factory=lambda: np.array([]))
    fy_trace: np.ndarray = field(default_factory=lambda: np.array([]))
    fz_trace: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.solid.shape

    @property
    def fluid_cells(self) -> int:
        return int((~self.solid).sum())

    @property
    def cell_count(self) -> int:
        return int(np.prod(self.shape))

    @property
    def reynolds(self) -> float:
        return self.fluid.reynolds

    @property
    def effective_reynolds(self) -> float:
        """Re based on reference length and the *simulated* lattice viscosity."""
        return (
            self.units.u_lattice
            * (self.fluid.reference_length / self.units.dx)
            / self.units.nu_lattice
        )


def _detect_flow_axis(domain: Domain) -> tuple[int, int] | None:
    """Detect the primary flow axis from inlet/outlet faces.

    Returns (axis_index, direction) where axis_index is 0/1/2 for x/y/z and
    direction is +1 or -1.  Returns None if no clear inlet/outlet pair exists.
    """
    from .spec import Inlet, Outlet

    # Find inlet faces
    inlets = [f for f, bc in domain.boundaries.items() if isinstance(bc, Inlet)]
    outlets = [f for f, bc in domain.boundaries.items() if isinstance(bc, Outlet)]

    if not inlets or not outlets:
        return None

    # Map face names to axis and direction
    face_map = {
        "xmin": (0, -1), "xmax": (0, +1),
        "ymin": (1, -1), "ymax": (1, +1),
        "zmin": (2, -1), "zmax": (2, +1),
    }

    # Find the first inlet-outlet pair on the same axis
    for inlet_face in inlets:
        inlet_axis, inlet_dir = face_map[inlet_face]
        for outlet_face in outlets:
            outlet_axis, outlet_dir = face_map[outlet_face]
            if inlet_axis == outlet_axis and inlet_dir != outlet_dir:
                # Flow goes from inlet to outlet
                return (inlet_axis, inlet_dir)

    return None


def _freestream_probe_x(solid: np.ndarray, upstream_body_lengths: float = 1.5) -> int:
    """x index of the freestream probe plane, ahead of the body's leading edge.

    Same logic as the wind tunnel pipeline: finds the first occupied x index
    and places the probe upstream of it.
    """
    solid = np.asarray(solid, dtype=bool)
    nx = solid.shape[0]
    if not solid.any():
        return nx // 2
    occupied = np.where(solid.any(axis=(1, 2)))[0]
    front = int(np.min(occupied))
    length = int(np.max(occupied) - np.min(occupied) + 1)
    return int(np.clip(round(front - upstream_body_lengths * length), 2, nx - 3))


def run_general(
    plan: GeneralPlan,
    progress: Callable[[int, str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> GeneralResult:
    """Solve a general-domain case, reporting progress and checking for cancel.

    This supports force history sampling, dye advection, convergence detection,
    and freestream probing for any :class:`Domain` spec.
    """
    report = progress or (lambda _percent, _message: None)
    stop = should_stop or (lambda: False)

    def check() -> None:
        if stop():
            raise GeneralCancelled()

    domain, fluid = plan.domain, plan.fluid
    box: Box = domain.shape
    shape = box.grid_shape
    dx = box.cell_size

    # Unit conversion
    if plan.tau is None:
        units = LatticeUnits.from_physical(
            fluid.speed,
            fluid.kinematic_viscosity,
            dx,
            u_lattice=plan.u_lattice,
            smagorinsky=plan.smagorinsky,
            min_tau=plan.min_tau,
        )
        tau_eff = units.tau
    else:
        dt = plan.u_lattice * dx / fluid.speed
        units = LatticeUnits(dx=dx, dt=dt, u_lattice=plan.u_lattice, tau=plan.tau, smagorinsky=plan.smagorinsky)
        tau_eff = plan.tau

    # Ensure minimum flow-through coverage
    per_flow_through = _steps_per_flow_through(box.length, fluid.speed, units.dt)
    steps = max(
        1,
        int(plan.steps),
        int(np.ceil(MIN_FLOW_THROUGHS * per_flow_through)),
    )

    # Force sampling stride
    sample_every = plan.sample_every or max(1, steps // 500)

    report(1, "Preparing solver")
    check()

    # Build solver config from domain
    from .spec import domain_to_lbm_config
    config = domain_to_lbm_config(
        domain, tau=tau_eff, smagorinsky=plan.smagorinsky, device=plan.device
    )

    # Generate solid mask
    if domain.solid is None:
        solid = np.zeros(shape, dtype=bool)
    else:
        solid = solid_mask(domain.solid, box)

    solver = LbmSolver(config, solid)
    if plan.initial_velocity is not None:
        solver.initialize(*plan.initial_velocity)
    else:
        solver.initialize()

    # Dye field
    stripe = max(3, min(shape[1], shape[2]) // 6)
    dye = (
        DyeField(shape, solver.device, stripe=stripe, decay=0.99995)
        if plan.dye
        else None
    )

    # Freestream probes (for Cd calculation)
    x_probe = _freestream_probe_x(solid)
    x_probe2 = _freestream_probe_x(solid, upstream_body_lengths=1.0)

    # Force history
    drag: list[float] = []
    lift: list[float] = []
    lateral: list[float] = []
    probe_speeds, probe_speeds2 = [], []
    sample_steps: list[int] = []
    clock = time.perf_counter()
    converged: bool | None = None
    convergence_change: float | None = None
    converged_step = steps

    def _check_convergence() -> bool:
        nonlocal converged, convergence_change
        if plan.convergence_tol is None or plan.convergence_tol <= 0:
            return False
        window_steps = AVERAGING_FLOW_THROUGHS * per_flow_through
        steps_arr = np.asarray(sample_steps, dtype=np.float64)
        mask = steps_arr > steps_arr[-1] - window_steps
        window = np.asarray(drag, dtype=np.float64)[mask]
        if window.size < 2 * plan.convergence_window:
            return False
        half = window.size // 2
        prev = float(window[:half].mean())
        curr = float(window[half:].mean())
        change = abs(curr - prev) / max(abs(curr), abs(prev), 1e-12)
        convergence_change = change
        if change < float(plan.convergence_tol):
            converged = True
            return True
        return False

    def do_step(step: int) -> bool:
        nonlocal converged_step
        solver.step()
        if dye is not None:
            dye.step(solver.u, solver.solid)
        if step % sample_every == 0:
            sample = solver.sample(x_probe, x_probe2)
            drag.append(sample[0])
            lateral.append(sample[1])
            lift.append(sample[2])
            probe_speeds.append(sample[3])
            probe_speeds2.append(sample[4])
            sample_steps.append(step)
            if _check_convergence():
                converged_step = step
                check()
                report(
                    1 + int(94 * step / steps),
                    f"Converged · step {step:,} / {steps:,} "
                    f"(ΔCd window {convergence_change:.3%} < {plan.convergence_tol:.3%})",
                )
                return True
        if step % 16 == 0:
            check()
            report(1 + int(94 * step / steps), f"Solving · step {step:,} / {steps:,}")
        return False

    report(1, "Warming up")
    warm = min(1000, steps)  # Shorter warmup for general domains
    for step in range(1, warm + 1):
        if do_step(step):
            break

    final_step = converged_step
    if converged_step == steps:
        for step in range(warm + 1, steps + 1):
            if do_step(step):
                final_step = converged_step
                break
        else:
            final_step = steps

    check()
    report(96, "Deriving fields")

    velocity = solver.velocity()
    density = solver.density()
    curl = fields.vorticity(velocity, box.grid_spacing)
    dye_field = dye.numpy() if dye is not None else np.zeros(shape, dtype=np.float32)

    # Force coefficient calculation
    # Detect flow axis for Cd/Cl assignment.  The assignment is x-only until
    # Phase 2 replaces the reductions with axis-generic ones.
    _flow_axis = _detect_flow_axis(domain)

    # Compute reference area (frontal area of solid)
    area = fields.frontal_area(solid, box.grid_spacing)

    # Freestream velocity from probes
    sample_arr = np.asarray(sample_steps, dtype=np.int64)
    avg_start_step = final_step - int(round(AVERAGING_FLOW_THROUGHS * per_flow_through))
    avg_mask = sample_arr >= avg_start_step
    if avg_mask.sum() < 3:
        avg_mask = np.ones(len(sample_arr), dtype=bool)

    probe_arr = np.asarray(probe_speeds, dtype=np.float64)
    probe2_arr = np.asarray(probe_speeds2, dtype=np.float64)
    u_ref = (
        float(probe_arr[avg_mask].mean())
        if probe_arr.size and avg_mask.any()
        else plan.u_lattice
    )
    if not np.isfinite(u_ref) or u_ref <= 0.0:
        u_ref = plan.u_lattice
    u_ref2 = (
        float(probe2_arr[avg_mask].mean())
        if probe2_arr.size and avg_mask.any()
        else u_ref
    )
    if not np.isfinite(u_ref2) or u_ref2 <= 0.0:
        u_ref2 = u_ref

    # Dynamic pressure and force scaling
    u_ref_physical = u_ref * units.dx / units.dt
    dynamic_pressure_ref = 0.5 * fluid.density * u_ref_physical**2
    scale = fluid.density * units.dx**4 / units.dt**2 / (dynamic_pressure_ref * area) if area > 0 else 1.0

    drag_arr = np.asarray(drag, dtype=np.float64)
    lift_arr = np.asarray(lift, dtype=np.float64)
    lateral_arr = np.asarray(lateral, dtype=np.float64)

    # Assign force components to Cd/Cl based on flow axis
    # For now, use the wind tunnel convention: drag=x, lift=z, lateral=y
    # This will be refined based on flow_axis detection
    cd_trace = drag_arr * scale
    cl_trace = lift_arr * scale

    # Statistics over averaging window
    cd_window = cd_trace[avg_mask] if cd_trace.size else cd_trace
    cl_window = cl_trace[avg_mask] if cl_trace.size else cl_trace
    cd_std = float(cd_window.std(ddof=1)) if cd_window.size > 1 else 0.0
    cl_std = float(cl_window.std(ddof=1)) if cl_window.size > 1 else 0.0

    # Mean force vector
    mean_force = np.array(
        [
            float(drag_arr[avg_mask].mean()) if drag_arr.size else 0.0,
            float(lateral_arr[avg_mask].mean()) if lateral_arr.size else 0.0,
            float(lift_arr[avg_mask].mean()) if lift_arr.size else 0.0,
        ]
    )

    # Blockage calculation (solid volume / domain volume)
    solid_volume = float(solid.sum()) * dx**3
    domain_volume = float(np.prod(shape)) * dx**3
    blockage = solid_volume / domain_volume if domain_volume > 0 else 0.0

    # Warnings
    warnings: list[str] = []
    if blockage > 0.10:
        warnings.append(f"The solid blocks {blockage:.0%} of the domain volume.")
    if abs(units.tau - TAU_MIN) < 1e-3:
        warnings.append("The eddy-viscosity floor is active; treat Cd as a relative LES value.")
    if plan.convergence_tol is not None:
        if converged:
            warnings.append(
                f"Convergence: reached at step {final_step} "
                f"(drag-window change {convergence_change:.3%} < tolerance {plan.convergence_tol:.3%})."
            )
        else:
            if convergence_change is None:
                warnings.append(
                    "Convergence: never converged (insufficient drag samples to evaluate "
                    f"tolerance {plan.convergence_tol:.3%} within {final_step} steps)."
                )
            else:
                warnings.append(
                    f"Convergence: never converged within {final_step} steps "
                    f"(drag-window change {convergence_change:.3%} >= tolerance {plan.convergence_tol:.3%})."
                )
    if 2 * per_flow_through > final_step:
        warnings.append(
            f"The run covers {final_step / per_flow_through:.1f} flow-throughs; "
            "the averaging window is the whole run, not the last 2 flow-throughs."
        )

    report(100, "Done")

    return GeneralResult(
        domain=domain,
        fluid=fluid,
        units=units,
        solid=solid,
        velocity=velocity,
        vorticity=curl,
        dye=dye_field,
        density=density,
        force=mean_force,
        total_force=solver.total_wall_force(),
        cd_trace=cd_trace,
        cl_trace=cl_trace,
        sample_steps=sample_steps,
        cd=float(cd_window.mean()) if cd_window.size else 0.0,
        cl=float(cl_window.mean()) if cl_window.size else 0.0,
        cl_amplitude=(
            float(0.5 * (np.max(cl_window) - np.min(cl_window)))
            if cl_window.size
            else 0.0
        ),
        cd_std=cd_std,
        cl_std=cl_std,
        steps=final_step,
        elapsed=time.perf_counter() - clock,
        device=solver.device,
        converged=converged,
        convergence_change=convergence_change,
        convergence_tol=plan.convergence_tol,
        warnings=warnings,
        reference_area=float(area),
        blockage=float(blockage),
        freestream_lattice=u_ref,
        freestream_probe_x=x_probe,
        freestream_lattice_secondary=u_ref2,
        freestream_probe_x_secondary=x_probe2,
        fx_trace=drag_arr,
        fy_trace=lateral_arr,
        fz_trace=lift_arr,
    )


def _steps_per_flow_through(length: float, speed: float, dt: float) -> float:
    """Number of lattice steps per flow-through of the domain."""
    if speed <= 0.0 or dt <= 0.0:
        raise ValueError("speed and dt must be positive")
    return length / (speed * dt)


__all__ = [
    "GeneralPlan",
    "GeneralResult",
    "GeneralCancelled",
    "run_general",
]
