"""One complete solve: mask in, fields and coefficients out.

This module is the boundary between the front end and the physics.  It
deliberately imports no GUI or plotting library, so the whole run can be
executed and tested from a script.  A front end only has to supply a
`should_stop()` callback.

What is stored in :class:`SolveResult` is the minimum needed to draw the
result and write a report: the velocity, its curl, the dye, density, and the
force history.  Nothing in here decides how the result looks.
"""

from __future__ import annotations

import os
import time
import warnings as py_warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import warp as wp

from . import fields
from .dye import DyeField
from .lattice import (
    TAU_MIN,
    VISUAL_SMAGORINSKY,
    VISUAL_U_LATTICE,
    LatticeUnits,
    clamp_visual_tau,
)
from .lbm import (
    FREE_SLIP_TUNNEL_MODES,
    TUNNEL_OUTLET_MODE,
    WALL_FACES,
    WALL_MODE_CODES,
    LbmConfig,
    LbmSolver,
)

# Set SSTREAM_PROFILE=1 to time each phase of the per-step loop and print a
# breakdown at the end of the run.  This is how host-side stalls (GPU->CPU
# readbacks, Python work) are found: whichever phase dominates wall time is
# the bottleneck, regardless of what the GPU is doing.
_PROFILE = os.environ.get("SSTREAM_PROFILE") == "1"
_phase: dict[str, float] = defaultdict(float)
from .preview import RunPreset
from .quality import WARMUP_STEPS, format_bytes
from .schema import FluidSpec, TunnelSpec
from .snapshots import (
    check_disk,
    snapshot_bytes,
    snapshot_steps,
    steps_per_flow_through,
    write_meta,
    write_solid_mask,
    write_velocity,
)
from .voxelize import VoxelResult


class SolveCancelled(Exception):
    """Raised when the caller asks a running solve to stop."""


# Minimum simulated time per run, in tunnel flow-throughs.  Shorter runs
# average over too little flow to report a coefficient honestly.
MIN_FLOW_THROUGHS = 5.0
# Flow-throughs at the end of the run used for the reported mean/std.
AVERAGING_FLOW_THROUGHS = 2.0


@dataclass(frozen=True)
class SolvePlan:
    mask: VoxelResult
    tunnel: TunnelSpec
    fluid: FluidSpec
    preset: RunPreset
    u_lattice: float = 0.06
    smagorinsky: float = 0.12
    visual: bool = False
    convergence_tol: float | None = None
    convergence_window: int = 40
    snapshots_dir: str | None = None
    snapshot_count: int = 0
    snapshot_dtype: str = "float16"
    placement: dict | None = None
    wall_modes: dict[str, str] | None = None
    moving_wall_speed: float | None = None
    # Minimum relaxation time.  The viscosity-derived tau for air on a
    # practical grid is ~0.500002, which is under-resolved; the CLI defaults
    # this to 0.6 (the audit's "numerically quiet" baseline).  0.0 keeps the
    # pure physics conversion for validation runs.
    min_tau: float = 0.0
    # Advect the passive dye every step.  Only the figure path reads it, so
    # headless coefficient runs can skip the extra kernel entirely.
    dye: bool = True

    def __post_init__(self) -> None:
        if self.mask.dimensions != self.tunnel.grid_shape:
            raise ValueError("the mask and tunnel grids do not match")
        if not 0.02 <= self.u_lattice <= 0.12:
            raise ValueError("u_lattice must stay in the weakly compressible range")
        if self.convergence_tol is not None and self.convergence_tol <= 0.0:
            raise ValueError("convergence_tol must be positive when set")
        if self.convergence_window < 5:
            raise ValueError("convergence_window must be >= 5")
        if self.wall_modes is not None:
            unknown = set(self.wall_modes) - set(WALL_FACES)
            if unknown:
                raise ValueError(f"unknown wall faces {sorted(unknown)}; expected {WALL_FACES}")
            for face, mode in self.wall_modes.items():
                if mode not in WALL_MODE_CODES:
                    raise ValueError(
                        f"wall mode for '{face}' must be one of {sorted(WALL_MODE_CODES)}, got {mode!r}"
                    )


@dataclass
class SolveResult:
    tunnel: TunnelSpec
    fluid: FluidSpec
    preset: RunPreset
    mask: VoxelResult
    units: LatticeUnits
    velocity: np.ndarray
    vorticity: np.ndarray
    dye: np.ndarray
    density: np.ndarray
    force: np.ndarray
    cd: float
    cl: float
    cl_amplitude: float
    cd_trace: np.ndarray
    cl_trace: np.ndarray
    steps: int
    elapsed: float
    device: str
    warmup_mlups: float = 0.0
    converged: bool | None = None
    convergence_change: float | None = None
    convergence_tol: float | None = None
    snapshot_dir: str | None = None
    snapshot_steps: list[int] = field(default_factory=list)
    snapshot_bytes: int = 0
    warnings: list[str] = field(default_factory=list)
    freestream_lattice: float = 0.0
    freestream_probe_x: int = 0
    freestream_lattice_secondary: float = 0.0
    freestream_probe_x_secondary: int = 0
    blockage: float = 0.0
    sample_steps: list[int] = field(default_factory=list)
    # Statistics over the averaging window (the last AVERAGING_FLOW_THROUGHS
    # flow-throughs of the run).  cd/cl/force are means over that window;
    # cd_std/cl_std are the sample standard deviations inside it.
    cd_std: float = 0.0
    cl_std: float = 0.0
    wall_modes: dict[str, str] = field(default_factory=dict)
    # Frontal (silhouette) area in m^2 used to normalise Cd.
    reference_area: float = 0.0
    # Optional surface mesh (placed/oriented, tunnel metres) for report
    # cover pages.  Populated by the CLI; None for headless/library runs.
    mesh_points: np.ndarray | None = None
    mesh_faces: np.ndarray | None = None
    mesh_stats: dict | None = None

    @property
    def cells(self) -> int:
        return int(np.prod(self.tunnel.grid_shape))

    @property
    def reynolds(self) -> float:
        return self.fluid.reynolds

    @property
    def effective_reynolds(self) -> float:
        """Re based on reference length and the *simulated* lattice viscosity.

        This is the Reynolds number the run actually sees; ``reynolds`` is
        the requested SI value, which a tau floor or visual pin can leave
        un-simulated.
        """
        return (
            self.units.u_lattice
            * (self.fluid.reference_length / self.units.dx)
            / self.units.nu_lattice
        )


def freestream_probe_x(solid: np.ndarray, upstream_body_lengths: float = 1.5) -> int:
    """x index of the freestream probe plane, ahead of the body's leading edge.

    The plane sits ``upstream_body_lengths`` body lengths in front of the
    first occupied x index, clamped to the interior of the grid.  A mask with
    no solid cells has no body to measure against, so its mid-plane is used.
    """
    solid = np.asarray(solid, dtype=bool)
    nx = solid.shape[0]
    if not solid.any():
        return nx // 2
    occupied = np.where(solid.any(axis=(1, 2)))[0]
    front = int(occupied.min())
    length = int(occupied.max() - occupied.min() + 1)
    return int(np.clip(round(front - upstream_body_lengths * length), 2, nx - 3))


def run_case(
    plan: SolvePlan,
    progress: Callable[[int, str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> SolveResult:
    """Solve one case, reporting integer progress and checking for a cancel."""
    report = progress or (lambda _percent, _message: None)
    stop = should_stop or (lambda: False)

    def check() -> None:
        if stop():
            raise SolveCancelled()

    tunnel, fluid, preset = plan.tunnel, plan.fluid, plan.preset
    _phase.clear()
    shape = tunnel.grid_shape
    u_lattice = VISUAL_U_LATTICE if plan.visual else plan.u_lattice
    smagorinsky = VISUAL_SMAGORINSKY if plan.visual else plan.smagorinsky
    units = LatticeUnits.from_physical(
        fluid.speed,
        fluid.kinematic_viscosity,
        tunnel.cell_size,
        u_lattice=u_lattice,
        smagorinsky=smagorinsky,
        min_tau=plan.min_tau,
    )
    if plan.visual:
        units = units.with_tau(clamp_visual_tau(units.tau))

    # Every run covers at least MIN_FLOW_THROUGHS flow-throughs and averages
    # over the last AVERAGING_FLOW_THROUGHS of them, so a short preset cannot
    # silently report an unconverged coefficient.
    per_flow_through = steps_per_flow_through(tunnel.length, fluid.speed, units.dt)
    steps = max(
        1,
        int(preset.steps),
        int(np.ceil(MIN_FLOW_THROUGHS * per_flow_through)),
    )

    # --- Snapshot plan: decide the steps, estimate disk, refuse early. ---
    cells_early = shape[0] * shape[1] * shape[2]
    snap_steps: list[int] = []
    snap_dir = Path(plan.snapshots_dir) if plan.snapshots_dir else None
    if plan.snapshot_count and snap_dir is None:
        raise ValueError("snapshots require a --snapshots DIR")
    if snap_dir is not None and plan.snapshot_count < 1:
        raise ValueError("snapshots require --snapshot-count N >= 1")
    if snap_dir is not None:
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_steps = snapshot_steps(steps, per_flow_through, plan.snapshot_count)
        estimated = snapshot_bytes(cells_early, len(snap_steps), plan.snapshot_dtype)
        free = check_disk(snap_dir, estimated)
        report(
            0,
            f"Snapshots    {len(snap_steps)} files, est {format_bytes(estimated)} "
            f"-> {snap_dir} ({format_bytes(free)} free)",
        )
    snap_set = set(snap_steps)

    report(1, "Preparing solver")
    check()
    wall_modes = (
        plan.wall_modes if plan.wall_modes is not None else FREE_SLIP_TUNNEL_MODES
    )
    solver = LbmSolver(
        LbmConfig(
            shape=shape,
            tau=units.tau,
            smagorinsky=smagorinsky,
            periodic=(False, False, False),
            inlet_speed=u_lattice,
            wall_modes=wall_modes,
            outlet_mode=TUNNEL_OUTLET_MODE,
            moving_wall_speed=(
                plan.moving_wall_speed
                if plan.moving_wall_speed is not None
                else u_lattice
            ),
        ),
        plan.mask.solid,
    )
    solver.initialize(ux=u_lattice)

    # Wider stripes survive the semi-Lagrangian numerical diffusion further
    # downstream, so the dye panel stays informative past the inlet region.
    stripe = max(3, min(shape[1], shape[2]) // 6)
    dye = (
        DyeField(shape, solver.device, stripe=stripe, decay=0.99995)
        if plan.dye
        else None
    )

    # Force history covers the whole run at a fixed stride.  Each sample is
    # a GPU->CPU sync that drains the launch queue, so the count is capped at
    # ~500: enough to back the averaging window (which still holds ~100+
    # samples) without paying a sync every couple of steps.
    sample_every = max(1, steps // 500)
    x_probe = freestream_probe_x(plan.mask.solid)
    # A second probe one body length upstream (vs 1.5 for the primary) gives a
    # cheap streamwise-sensitivity check on the measured freestream.
    x_probe2 = freestream_probe_x(plan.mask.solid, upstream_body_lengths=1.0)
    drag, lift, lateral, probe_speeds, probe_speeds2 = [], [], [], [], []
    sample_steps: list[int] = []
    clock = time.perf_counter()
    warm = min(WARMUP_STEPS, steps)
    warmup_mlups = 0.0
    cells = cells_early
    snap_bytes_written = 0
    snap_files_written = 0
    converged: bool | None = None
    convergence_change: float | None = None
    converged_step = steps

    # Lattice Mach guard: past ~0.3 the weakly compressible model's errors
    # dominate, so the run is flagged instead of silently reporting garbage.
    mach_limit = 0.3
    mach_tripped = False

    def _check_convergence() -> bool:
        nonlocal converged, convergence_change
        if plan.convergence_tol is None or plan.convergence_tol <= 0:
            return False
        # Step-based window: the last AVERAGING_FLOW_THROUGHS flow-throughs of
        # samples, split in halves.  A sample-count window would shrink as the
        # history stride grows, so the window is defined in steps instead.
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
        nonlocal mach_tripped, snap_bytes_written, snap_files_written, converged_step
        t0 = time.perf_counter() if _PROFILE else 0.0
        solver.step()
        if _PROFILE:
            _phase["solver.step"] += time.perf_counter() - t0
            t0 = time.perf_counter()
        if dye is not None:
            dye.step(solver.u, solver.solid)
        if _PROFILE:
            _phase["dye.step"] += time.perf_counter() - t0
            t0 = time.perf_counter()
        if snap_dir is not None and step in snap_set:
            snap_bytes_written += write_velocity(
                snap_dir, step, solver.u.numpy(), plan.snapshot_dtype,
                density=solver.density()
            )
            snap_files_written += 1
        if step % sample_every == 0:
            # One GPU->CPU sync for force + both probe planes (was three).
            sample = solver.sample(x_probe, x_probe2)
            drag.append(sample[0])
            lateral.append(sample[1])
            lift.append(sample[2])
            probe_speeds.append(sample[3])
            probe_speeds2.append(sample[4])
            sample_steps.append(step)
            if _PROFILE:
                _phase["force/probe sampling"] += time.perf_counter() - t0
                t0 = time.perf_counter()
            if _check_convergence():
                converged_step = step
                check()
                report(
                    1 + int(94 * step / steps),
                    f"Converged · step {step:,} / {steps:,} "
                    f"(ΔCd window {convergence_change:.3%} < {plan.convergence_tol:.3%})",
                )
                return True
        if step % 64 == 0 and not mach_tripped:
            if solver.max_speed() > mach_limit:
                mach_tripped = True
                py_warnings.warn(
                    f"max lattice speed exceeded {mach_limit} (Mach guard); "
                    "the low-Mach assumption is invalid and the force "
                    "history is not meaningful",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if step % 16 == 0:
            check()
            report(1 + int(94 * step / steps), f"Solving · step {step:,} / {steps:,}")
        if _PROFILE:
            _phase["snapshots+checks+progress"] += time.perf_counter() - t0
        return False

    report(1, "Warming up")
    warm_start = time.perf_counter()
    for step in range(1, warm + 1):
        if do_step(step):
            break
    wp.synchronize()
    warm_seconds = time.perf_counter() - warm_start
    warm_done = min(warm, converged_step)
    if warm_done and warm_seconds > 0.0:
        warmup_mlups = cells * warm_done / warm_seconds / 1e6
        report(
            2,
            f"Warm-up {warm_done} steps at {warmup_mlups:.1f} MLUPs · "
            f"est {steps:,} steps ≈ {steps / warmup_mlups:.1f} s",
        )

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
    curl = fields.vorticity(velocity, tunnel.grid_spacing)
    dye_field = dye.numpy() if dye is not None else np.zeros(shape, dtype=np.float32)

    area = fields.frontal_area(plan.mask.solid, tunnel.grid_spacing)
    # Cd uses the *measured* freestream at the upstream probe, averaged over
    # the averaging window (the last AVERAGING_FLOW_THROUGHS flow-throughs).
    # The nominal inlet speed is only a setup parameter: a boundary layer or
    # an unsettled tunnel makes it differ from the flow the body actually sees.
    sample_arr = np.asarray(sample_steps, dtype=np.int64)
    avg_start_step = final_step - int(
        round(AVERAGING_FLOW_THROUGHS * per_flow_through)
    )
    avg_mask = sample_arr >= avg_start_step
    if avg_mask.sum() < 3:
        # Too few samples inside the window (very short or cancelled run):
        # fall back to the whole trace rather than report a 1-sample mean.
        avg_mask = np.ones(len(sample_arr), dtype=bool)
    probe_arr = np.asarray(probe_speeds, dtype=np.float64)
    probe2_arr = np.asarray(probe_speeds2, dtype=np.float64)
    u_ref = (
        float(probe_arr[avg_mask].mean())
        if probe_arr.size and avg_mask.any()
        else u_lattice
    )
    if not np.isfinite(u_ref) or u_ref <= 0.0:
        u_ref = u_lattice
    u_ref2 = (
        float(probe2_arr[avg_mask].mean())
        if probe2_arr.size and avg_mask.any()
        else u_ref
    )
    if not np.isfinite(u_ref2) or u_ref2 <= 0.0:
        u_ref2 = u_ref
    u_ref_physical = u_ref * units.dx / units.dt
    dynamic_pressure_ref = 0.5 * fluid.density * u_ref_physical**2
    scale = fluid.density * units.dx**4 / units.dt**2 / (dynamic_pressure_ref * area)
    drag = np.asarray(drag, dtype=np.float64)
    lift = np.asarray(lift, dtype=np.float64)
    lateral = np.asarray(lateral, dtype=np.float64)
    # A body in a +x-going flow is pushed downstream: force on the body in
    # +x is positive drag, so Cd uses +force[0] without any sign flip.
    cd_trace = drag * scale
    cl_trace = lift * scale
    # Instability guard: a blown-up solve leaves NaN across the fields, which
    # silently empties every report figure and prints "nan" for Cd/Cl.
    field_nan = (
        not np.isfinite(velocity).all()
        or not np.isfinite(density).all()
        or not np.isfinite(cd_trace).all()
    )
    cd_window = cd_trace[avg_mask] if cd_trace.size else cd_trace
    cl_window = cl_trace[avg_mask] if cl_trace.size else cl_trace
    mean_force = np.array(
        [
            float(drag[avg_mask].mean()) if drag.size else 0.0,
            float(lateral[avg_mask].mean()) if lateral.size else 0.0,
            float(lift[avg_mask].mean()) if lift.size else 0.0,
        ]
    )
    cd_std = (
        float(cd_window.std(ddof=1))
        if cd_window.size > 1
        else 0.0
    )
    cl_std = (
        float(cl_window.std(ddof=1))
        if cl_window.size > 1
        else 0.0
    )

    if plan.convergence_tol is not None and plan.convergence_tol > 0 and converged is not True:
        converged = False

    warnings: list[str] = list(plan.mask.warnings)
    if plan.mask.solid_count / cells > 0.10:
        warnings.append("The model blocks more than 10% of the tunnel volume; Cd is confinement-biased.")
    blockage = area / (tunnel.width * tunnel.height)
    if blockage > 0.10:
        warnings.append(f"The model blocks {blockage:.0%} of the tunnel cross-section; Cd is confinement-biased.")
    if u_ref > 0.0 and abs(u_ref2 - u_ref) / u_ref > 0.10:
        warnings.append(
            f"Freestream probe sensitivity: the secondary probe plane "
            f"(x={x_probe2}, 1.0 body lengths upstream) measures "
            f"{u_ref2 / u_ref - 1.0:+.1%} versus the primary; the tunnel "
            "flow is still developing along x."
        )
    if abs(units.tau - TAU_MIN) < 1e-3:
        warnings.append("The eddy-viscosity floor is active; treat Cd as a relative LES value.")
    if mach_tripped:
        warnings.append(
            "max lattice speed exceeded 0.3; the low-Mach assumption is invalid, "
            "Cd/Cl are not meaningful."
        )
    if field_nan:
        warnings.append(
            "The solution went non-finite (NaN); Cd/Cl and the field figures "
            "are invalid. Try --visual or a lower --speed."
        )
    if not plan.mask.watertight:
        warnings.append("The surface is not watertight; the solid mask is approximate.")
    if plan.visual:
        warnings.append(
            "Visual mode: tau pinned and parameters chosen for stability/visuals; "
            "Cd not calibrated."
        )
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

    if snap_dir is not None:
        write_solid_mask(snap_dir, plan.mask.solid)
        write_meta(
            snap_dir, tunnel, plan.placement or {}, snap_steps,
            units, plan.smagorinsky,
        )
        report(
            99,
            f"Snapshots    wrote {snap_files_written} files "
            f"({format_bytes(snap_bytes_written)}) -> {snap_dir}",
        )

    report(100, "Done")
    if _PROFILE:
        total = sum(_phase.values())
        lines = [
            f"  {name:28s} {secs:8.1f} s  {100 * secs / max(total, 1e-9):5.1f}%"
            for name, secs in sorted(_phase.items(), key=lambda kv: -kv[1])
        ]
        for name, secs in sorted(solver.step_profile.items(), key=lambda kv: -kv[1]):
            lines.append(
                f"  solver.{name:22s} {secs:8.1f} s  (inside solver.step)"
            )
        report(100, "Step profile (SSTREAM_PROFILE=1):\n" + "\n".join(lines))
    return SolveResult(
        tunnel=tunnel,
        fluid=fluid,
        preset=preset,
        mask=plan.mask,
        units=units,
        velocity=velocity,
        vorticity=curl,
        dye=dye_field,
        density=density,
        force=mean_force,
        cd=float(cd_window.mean()) if cd_window.size else 0.0,
        cl=float(cl_window.mean()) if cl_window.size else 0.0,
        cl_amplitude=(
            float(0.5 * (cl_window.max() - cl_window.min()))
            if cl_window.size
            else 0.0
        ),
        cd_std=cd_std,
        reference_area=float(area),
        cl_std=cl_std,
        wall_modes=dict(wall_modes),
        freestream_lattice=u_ref,
        freestream_probe_x=x_probe,
        freestream_lattice_secondary=u_ref2,
        freestream_probe_x_secondary=x_probe2,
        blockage=float(blockage),
        cd_trace=cd_trace,
        cl_trace=cl_trace,
        sample_steps=sample_steps,
        steps=final_step,
        elapsed=time.perf_counter() - clock,
        device=solver.device,
        warmup_mlups=warmup_mlups,
        converged=converged,
        convergence_change=convergence_change,
        convergence_tol=plan.convergence_tol,
        snapshot_dir=str(snap_dir) if snap_dir else None,
        snapshot_steps=snap_steps,
        snapshot_bytes=snap_bytes_written,
        warnings=warnings,
    )


def export_force_csv(result: SolveResult, output_path: Path) -> Path:
    """Export force history as CSV for analysis.

    Writes drag, lift, and lateral force traces with step numbers.
    """
    import csv

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "cd", "cl", "cl_amplitude"])

        n_samples = len(result.cd_trace)
        if n_samples > 0 and len(result.sample_steps) == n_samples:
            steps = [int(s) for s in result.sample_steps]
        elif n_samples > 0:
            steps_per_sample = result.steps / n_samples if n_samples > 0 else 1
            steps = [int((i + 1) * steps_per_sample) for i in range(n_samples)]
        else:
            steps = []

        for step, cd, cl in zip(steps, result.cd_trace, result.cl_trace):
            writer.writerow([step, f"{cd:.6f}", f"{cl:.6f}", f"{result.cl_amplitude:.6f}"])

    return output_path
