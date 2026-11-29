"""Matplotlib-only report figures and PDF for a finished solve.

This module deliberately avoids PyVista/VTK: it reads the numpy fields already
stored on :class:`sstream.pipeline.SolveResult` and draws 2D slices, silhouettes,
force traces, and slice streamlines.  Nothing here runs the solver or imports a
GUI toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import fields
from .lattice import LatticeUnits
from .preview import RunPreset
from .schema import FluidSpec, TunnelSpec


@dataclass
class ReportData:
    """Plain arrays/specs needed to draw a report without a SolveResult."""

    tunnel: TunnelSpec
    fluid: FluidSpec
    preset: RunPreset
    units: LatticeUnits
    velocity: np.ndarray
    density: np.ndarray
    vorticity: np.ndarray
    dye: np.ndarray
    solid: np.ndarray
    cd_trace: np.ndarray
    cl_trace: np.ndarray
    sample_steps: np.ndarray
    cd: float
    cl: float
    cl_amplitude: float
    steps: int
    elapsed: float
    device: str
    converged: bool | None = None
    convergence_change: float | None = None
    convergence_tol: float | None = None
    freestream_lattice: float = 0.0
    freestream_probe_x: int = 0
    cd_std: float = 0.0
    cl_std: float = 0.0
    reference_area: float = 0.0
    warnings: list[str] = field(default_factory=list)
    model_name: str = ""
    # Optional placed surface mesh (tunnel metres) for the cover pages.
    mesh_points: np.ndarray | None = None
    mesh_faces: np.ndarray | None = None
    mesh_stats: dict | None = None

    @classmethod
    def from_result(cls, result, model_name: str = "") -> "ReportData":
        sample_steps = np.asarray(getattr(result, "sample_steps", []), dtype=int)
        return cls(
            tunnel=result.tunnel,
            fluid=result.fluid,
            preset=result.preset,
            units=result.units,
            velocity=np.asarray(result.velocity),
            density=np.asarray(result.density),
            vorticity=np.asarray(result.vorticity),
            dye=np.asarray(result.dye),
            solid=np.asarray(result.mask.solid, dtype=bool),
            cd_trace=np.asarray(result.cd_trace, dtype=float),
            cl_trace=np.asarray(result.cl_trace, dtype=float),
            sample_steps=sample_steps,
            cd=float(result.cd),
            cl=float(result.cl),
            cl_amplitude=float(result.cl_amplitude),
            cd_std=float(getattr(result, "cd_std", 0.0)),
            cl_std=float(getattr(result, "cl_std", 0.0)),
            reference_area=float(getattr(result, "reference_area", 0.0)),
            steps=int(result.steps),
            elapsed=float(result.elapsed),
            device=str(result.device),
            converged=result.converged,
            convergence_change=result.convergence_change,
            convergence_tol=result.convergence_tol,
            freestream_lattice=float(result.freestream_lattice),
            freestream_probe_x=int(result.freestream_probe_x),
            warnings=list(result.warnings),
            model_name=model_name,
            mesh_points=getattr(result, "mesh_points", None),
            mesh_faces=getattr(result, "mesh_faces", None),
            mesh_stats=getattr(result, "mesh_stats", None),
        )


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _cell_centers(tunnel: TunnelSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nx, ny, nz = tunnel.grid_shape
    dx, dy, dz = tunnel.grid_spacing
    ox, oy, oz = tunnel.grid_origin
    x = ox + (np.arange(nx) + 0.5) * dx
    y = oy + (np.arange(ny) + 0.5) * dy
    z = oz + (np.arange(nz) + 0.5) * dz
    return x, y, z


def _body_planes(data: ReportData) -> dict[str, int]:
    """Slice indices that actually cut through the body.

    A mid-tunnel plane can miss a low, thin, or small body entirely, which is
    why some reports showed flat panels.  Picking the plane with the most
    solid cells guarantees the body is visible; centre planes are the
    fallback for empty masks.
    """
    solid = data.solid
    nx, ny, nz = solid.shape

    def pick(counts: np.ndarray, mid: int) -> int:
        counts = np.asarray(counts, dtype=float)
        if counts.size == 0 or counts.max() <= 0:
            return mid
        # argmax alone returns the *first* max, which for a flat-topped body
        # (e.g. a box spanning several z layers) lands on the bottom edge.
        # Prefer the near-max plane closest to the body's centroid instead.
        centroid = float(np.average(np.arange(counts.size), weights=counts))
        candidates = np.nonzero(counts >= 0.9 * counts.max())[0]
        return int(candidates[np.argmin(np.abs(candidates - centroid))])

    return {
        "top": pick(solid.sum(axis=(0, 1)), nz // 2),      # x-y plane, z index
        "side": pick(solid.sum(axis=(0, 2)), ny // 2),     # x-z plane, y index
        "front": pick(solid.sum(axis=(1, 2)), nx // 2),    # y-z plane, x index
    }


def _clim(arr: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> tuple[float, float]:
    """Percentile colour limits so a few outliers cannot wash out a panel."""
    finite = np.asarray(arr, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    a, b = np.percentile(finite, [lo, hi])
    if not np.isfinite(a) or not np.isfinite(b) or b <= a:
        a, b = float(finite.min()), float(finite.max())
    if b <= a:
        b = a + 1.0
    return float(a), float(b)


def _extent_x(tunnel: TunnelSpec) -> tuple[float, float]:
    return (tunnel.x_min, tunnel.x_max)


def _effective_reynolds(data: ReportData) -> float:
    units, fluid = data.units, data.fluid
    return (
        units.u_lattice
        * (fluid.reference_length / units.dx)
        / units.nu_lattice
    )


def _u_inf(data: ReportData) -> float:
    """Measured freestream in lattice units, for U/U_inf normalisation."""
    u = float(data.freestream_lattice)
    return u if np.isfinite(u) and u > 0.0 else float(data.units.u_lattice)


def _summary_lines(data: ReportData) -> list[str]:
    tunnel, fluid, units = data.tunnel, data.fluid, data.units
    lines = [
        f"model: {data.model_name or 'unknown'}",
        f"tunnel: {tunnel.length:.3f} x {tunnel.width:.3f} x {tunnel.height:.3f} m, "
        f"grid {tunnel.grid_shape[0]}x{tunnel.grid_shape[1]}x{tunnel.grid_shape[2]} "
        f"({data.tunnel.cell_count:,} cells)",
        f"fluid: U={fluid.speed:.3g} m/s, nu={fluid.kinematic_viscosity:.3g} m^2/s, "
        f"Re={fluid.reynolds:.3g} (requested, not simulated); "
        f"Re_eff={_effective_reynolds(data):.3g} (lattice)",
        f"lattice: dx={units.dx:.4g} m, dt={units.dt:.4g} s, u={units.u_lattice:.4g}, "
        f"tau={units.tau:.4f}, preset={data.preset.name} "
        f"({data.preset.cells_streamwise} cells, {data.steps} steps run)",
        f"resolution: {data.preset.name} grid; use --cells/--quality final for finer "
        "voxelization, smoother figures, and longer force sampling",
        f"result: Cd={data.cd:.3g} ± {data.cd_std:.3g}, Cl={data.cl:.3g} ± {data.cl_std:.3g}, "
        f"|Cl|amp={data.cl_amplitude:.3g}, converged={data.converged}, "
        f"steps={data.steps}, elapsed={data.elapsed:.1f} s, device={data.device}",
    ]
    if data.converged is not None:
        lines.append(
            f"convergence: {'converged' if data.converged else 'not converged'}"
            + (f", window change={data.convergence_change:.3%}" if data.convergence_change is not None else "")
        )
    if data.warnings:
        lines.append("warnings: " + "; ".join(data.warnings[:4]))
    return lines


def _wrap(text: str, width: int = 105) -> list[str]:
    """Greedy word wrap; ``bbox_inches='tight'`` would otherwise let one long
    warning stretch the figure canvas (and the PNG width) without limit."""
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or [""]


def _text_figure(title: str, lines: list[str], width: float = 10.0, height: float = 6.0):
    plt = _plt()
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.axis("off")
    ax.text(0.0, 1.0, title, fontsize=16, weight="bold", va="top")
    wrapped = [w for line in lines for w in _wrap(line)]
    ax.text(0.0, 0.92, "\n".join(wrapped), fontsize=10, va="top", family="monospace")
    return fig


def _summary_figure(data: ReportData):
    return _text_figure(f"S-Stream report: {data.model_name or 'model'}", _summary_lines(data))


def _limitations_figure(data: ReportData):
    lines = [
        "Scope: low-Reynolds LBM validation only (Poiseuille, cylinder, sphere).",
        "Not validated for automotive-scale or high-Re external aero.",
        "Geometry is voxelized: thin features are lost and surfaces stair-step.",
        "Cd/Cl are indicative for shape/orientation comparison, not absolute drag.",
        "Blockage is reported but not corrected; default walls are free-slip on all faces (--moving-floor opts into a moving floor).",
        "Streamlines are 2D slice streamlines from the stored velocity field, not 3D pathlines.",
        "Visual mode pins tau/u_lattice for stability; coefficients are not calibrated there.",
        "Grid is preset-limited; use --cells/--quality final for finer voxelization and longer sampling.",
    ]
    if data.units.viscosity_clamped:
        lines.append("Note: viscosity was clamped to the stable tau floor for this run.")
    return _text_figure("Limitations", lines, height=5.0)


def _setup_figure(data: ReportData):
    plt = _plt()
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    tunnel = data.tunnel

    top = data.solid.any(axis=2)
    axes[0].imshow(top.T.astype(float), origin="lower", extent=(tunnel.x_min, tunnel.x_max, tunnel.y_min, tunnel.y_max), cmap="gray_r", alpha=0.7, interpolation="nearest")
    axes[0].add_patch(Rectangle((tunnel.x_min, tunnel.y_min), tunnel.length, tunnel.width, fill=False, edgecolor="white", linewidth=1.0))
    axes[0].set_xlim(tunnel.x_min, tunnel.x_max)
    axes[0].set_ylim(tunnel.y_min, tunnel.y_max)
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].set_title("Top view silhouette")
    axes[0].set_aspect("equal", adjustable="box")

    side = data.solid.any(axis=1)
    axes[1].imshow(side.T.astype(float), origin="lower", extent=(tunnel.x_min, tunnel.x_max, tunnel.z_min, tunnel.z_max), cmap="gray_r", alpha=0.7, interpolation="nearest")
    axes[1].add_patch(Rectangle((tunnel.x_min, tunnel.z_min), tunnel.length, tunnel.height, fill=False, edgecolor="white", linewidth=1.0))
    axes[1].axhline(tunnel.floor_z, color="white", linewidth=0.8, alpha=0.6)
    axes[1].set_xlim(tunnel.x_min, tunnel.x_max)
    axes[1].set_ylim(tunnel.z_min, tunnel.z_max)
    axes[1].set_xlabel("x (m)")
    axes[1].set_ylabel("z (m)")
    axes[1].set_title("Side view silhouette")
    axes[1].set_aspect("equal", adjustable="box")

    caption = " | ".join(_summary_lines(data)[:3])
    fig.text(0.5, 0.02, "\n".join(_wrap(caption, width=150)), ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def _nan_heavy(arr: np.ndarray, frac: float = 0.5) -> bool:
    """True when more than ``frac`` of the finite-check fails (solver blew up)."""
    a = np.asarray(arr)
    if a.size == 0:
        return False
    return float(np.isfinite(a).mean()) < (1.0 - frac)


def _forces_figure(data: ReportData):
    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    n = len(data.cd_trace)
    if n == 0 or not (
        np.isfinite(data.cd_trace).any() and np.isfinite(data.cl_trace).any()
    ):
        for ax in axes:
            ax.text(0.5, 0.5, "no finite force samples (solver unstable)",
                    ha="center", va="center", transform=ax.transAxes)
        return fig
    x = data.sample_steps if len(data.sample_steps) == n else np.arange(n)
    axes[0].plot(x, data.cd_trace, lw=0.8, label="Cd")
    axes[0].axhline(data.cd, color="tab:red", lw=0.8, ls="--", label="mean")
    axes[0].set_ylabel("Cd")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(x, data.cl_trace, lw=0.8, label="Cl")
    axes[1].axhline(data.cl, color="tab:red", lw=0.8, ls="--", label="mean")
    axes[1].axhline(data.cl + data.cl_amplitude, color="tab:green", lw=0.6, ls=":", label="±amp")
    axes[1].axhline(data.cl - data.cl_amplitude, color="tab:green", lw=0.6, ls=":")
    axes[1].set_ylabel("Cl")
    axes[1].set_xlabel("step")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"Force history ({data.model_name or 'model'})")
    fig.tight_layout()
    return fig


def _imshow_scalar(ax, arr2d, extent, cmap, title, cbar_label, clim=None):
    kwargs = {}
    if clim is not None:
        kwargs["vmin"], kwargs["vmax"] = clim
    im = ax.imshow(arr2d, origin="lower", extent=extent, cmap=cmap, interpolation="nearest", **kwargs)
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y/z (m)")
    ax.set_aspect("equal", adjustable="box")
    fig = ax.figure
    fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)


def _slice_figure(data: ReportData):
    plt = _plt()
    tunnel = data.tunnel
    planes = _body_planes(data)
    k = planes["top"]
    x, y, z = _cell_centers(tunnel)
    extent = (tunnel.x_min, tunnel.x_max, tunnel.y_min, tunnel.y_max)
    speed = fields.speed(data.velocity[:, :, k, :]) / _u_inf(data)
    probe_x = int(np.clip(data.freestream_probe_x, 0, data.density.shape[0] - 1))
    probe_density = data.density[probe_x]
    probe_fluid = probe_density[~data.solid[probe_x]]
    rho_ref = float(probe_fluid.mean()) if probe_fluid.size else float(probe_density.mean())
    cp = fields.pressure_coefficient(
        data.density, data.units.u_lattice, reference_density=rho_ref
    )[:, :, k]
    vort = np.linalg.norm(data.vorticity[:, :, k, :], axis=-1)
    dye = data.dye[:, :, k]
    zc = float(z[k])
    # Diverging colormap: keep the limits symmetric about Cp=0 so neutral
    # pressure stays white instead of drifting toward one end.
    cp_lo, cp_hi = _clim(cp)
    cp_half = max(abs(cp_lo), abs(cp_hi))
    cp_clim = (-cp_half, cp_half)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    _imshow_scalar(axes[0, 0], speed.T, extent, "viridis", f"Velocity magnitude (x-y, z={zc:.2f} m)", "U/U_inf", _clim(speed))
    _imshow_scalar(axes[0, 1], cp.T, extent, "RdBu_r", f"Pressure coefficient Cp (x-y, z={zc:.2f} m)", "Cp", cp_clim)
    _imshow_scalar(axes[1, 0], vort.T, extent, "magma", f"Vorticity magnitude (x-y, z={zc:.2f} m)", "|omega|", _clim(vort))
    _imshow_scalar(axes[1, 1], dye.T, extent, "inferno", f"Dye (x-y, z={zc:.2f} m)", "dye", (0.0, 1.0))
    fig.suptitle(f"Body-plane fields ({data.model_name or 'model'})")
    if _nan_heavy(speed) or _nan_heavy(vort):
        fig.text(0.5, 0.01, "warning: field contains NaN — solver went unstable; "
                 "this figure is invalid", ha="center", fontsize=9, color="tab:red")
    fig.tight_layout()
    return fig


def _plane(data: ReportData, view: str):
    tunnel = data.tunnel
    planes = _body_planes(data)
    x, y, z = _cell_centers(tunnel)
    if view == "top":
        k = planes["top"]
        vel = data.velocity[:, :, k, :]
        solid = data.solid[:, :, k]
        speed = fields.speed(vel) / _u_inf(data)
        u, v = vel[..., 0].T, vel[..., 1].T
        return {
            "x": x, "y": y, "speed": speed.T, "u": u, "v": v,
            "solid": solid.T.astype(float), "extent": (tunnel.x_min, tunnel.x_max, tunnel.y_min, tunnel.y_max),
            "xlabel": "x (m)", "ylabel": "y (m)", "title": f"Top view streamlines (z={z[k]:.2f} m)",
        }
    if view == "side":
        j = planes["side"]
        vel = data.velocity[:, j, :, :]
        solid = data.solid[:, j, :]
        speed = fields.speed(vel) / _u_inf(data)
        u, v = vel[..., 0].T, vel[..., 2].T
        return {
            "x": x, "y": z, "speed": speed.T, "u": u, "v": v,
            "solid": solid.T.astype(float), "extent": (tunnel.x_min, tunnel.x_max, tunnel.z_min, tunnel.z_max),
            "xlabel": "x (m)", "ylabel": "z (m)", "title": f"Side view streamlines (y={y[j]:.2f} m)",
        }
    if view == "front":
        i = planes["front"]
        vel = data.velocity[i, :, :, :]
        solid = data.solid[i, :, :]
        speed = fields.speed(vel) / _u_inf(data)
        u, v = vel[..., 1].T, vel[..., 2].T
        return {
            "x": y, "y": z, "speed": speed.T, "u": u, "v": v,
            "solid": solid.T.astype(float), "extent": (tunnel.y_min, tunnel.y_max, tunnel.z_min, tunnel.z_max),
            "xlabel": "y (m)", "ylabel": "z (m)", "title": f"Front view streamlines (x={x[i]:.2f} m)",
        }
    raise ValueError(f"unknown view {view!r}")


def _streamline_figure(data: ReportData, view: str):
    plt = _plt()
    plane = _plane(data, view)
    fig, ax = plt.subplots(figsize=(10, 5))
    lo, hi = _clim(plane["speed"])
    levels = np.linspace(lo, hi, 15)
    cf = ax.contourf(plane["x"], plane["y"], plane["speed"], levels=levels, cmap="viridis", alpha=0.8)
    ax.streamplot(plane["x"], plane["y"], plane["u"], plane["v"], color="white", linewidth=0.55, density=1.4)
    ax.imshow(plane["solid"], origin="lower", extent=plane["extent"], cmap="gray_r", alpha=0.65, interpolation="nearest")
    ax.set_xlim(plane["extent"][0], plane["extent"][1])
    ax.set_ylim(plane["extent"][2], plane["extent"][3])
    ax.set_xlabel(plane["xlabel"])
    ax.set_ylabel(plane["ylabel"])
    ax.set_title(f"{plane['title']} ({data.model_name or 'model'})")
    ax.set_aspect("equal", adjustable="box")
    fig.colorbar(cf, ax=ax, label="U/U_inf", fraction=0.046, pad=0.04)
    if _nan_heavy(plane["speed"]):
        fig.text(0.5, 0.01, "warning: field contains NaN — solver went unstable; "
                 "this figure is invalid", ha="center", fontsize=9, color="tab:red")
    fig.tight_layout()
    return fig


_COVER_MAX_FACES = 60000


def _cover_mesh(data: ReportData):
    """(points, faces) for rendering, decimated to a drawable size."""
    if data.mesh_points is None or data.mesh_faces is None:
        return None
    points = np.asarray(data.mesh_points, dtype=float)
    faces = np.asarray(data.mesh_faces, dtype=np.int64)
    if points.ndim != 2 or faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        return None
    if len(faces) > _COVER_MAX_FACES:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(faces), _COVER_MAX_FACES, replace=False))
        faces = faces[idx]
    return points, faces


def _tunnel_corners(tunnel: TunnelSpec) -> np.ndarray:
    x0, x1 = tunnel.x_min, tunnel.x_max
    y0, y1 = tunnel.y_min, tunnel.y_max
    z0, z1 = tunnel.z_min, tunnel.z_max
    return np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ]
    )


_TUNNEL_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def _draw_mesh_view(ax, data: ReportData, elev: float, azim: float) -> bool:
    """Draw the placed mesh plus tunnel wireframe; False if no mesh."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    mesh = _cover_mesh(data)
    if mesh is None:
        return False
    points, faces = mesh
    polys = points[faces]

    normals = np.cross(polys[:, 1] - polys[:, 0], polys[:, 2] - polys[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 0
    normals[valid] /= norms[valid, None]
    light = np.array([0.4, 0.5, 0.75])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(normals @ light)
    base = np.array([0.55, 0.65, 0.85])
    colors = np.clip(base[None, :] * shade[:, None], 0.0, 1.0)
    colors[~valid] = base

    ax.add_collection3d(
        Poly3DCollection(polys, facecolors=colors, edgecolors="none", linewidths=0)
    )

    tunnel = data.tunnel
    corners = _tunnel_corners(tunnel)
    edges = np.array([[corners[a], corners[b]] for a, b in _TUNNEL_EDGES])
    ax.add_collection3d(
        Line3DCollection(edges, colors="#888888", linewidths=0.6, alpha=0.7)
    )

    pad = 0.03 * tunnel.length
    ax.set_xlim(tunnel.x_min - pad, tunnel.x_max + pad)
    ax.set_ylim(tunnel.y_min - pad, tunnel.y_max + pad)
    ax.set_zlim(tunnel.z_min - pad, tunnel.z_max + pad)
    ax.set_box_aspect((tunnel.length, tunnel.width, tunnel.height))
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    return True


def _fmt_stat(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if abs(value) >= 1e6 or (abs(value) < 1e-4 and value != 0):
            return f"{value:.4e}"
        return f"{value:,.4f}"
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(_fmt_stat(v) for v in value) + ")"
    return str(value)


def _cover_stats_rows(data: ReportData) -> list[tuple[str, str]]:
    stats = data.mesh_stats or {}
    rows = [
        ("File", data.model_name or "unknown"),
        ("Vertices", stats.get("vertices", "n/a")),
        ("Faces", stats.get("faces", "n/a")),
        ("Watertight", "Yes" if stats.get("watertight") else "No"),
        ("Source surface area (source units²)", _fmt_stat(stats.get("source_surface_area"))),
        ("Placed surface area (m²)", _fmt_stat(stats.get("placed_surface_area_m2"))),
        ("Volume", _fmt_stat(stats.get("volume"))),
        ("Placed extents (x,y,z)", _fmt_stat(stats.get("extents"))),
        ("Tunnel", f"{data.tunnel.length:.3f} x {data.tunnel.width:.3f} x "
                   f"{data.tunnel.height:.3f} m"),
        ("Grid", f"{data.tunnel.grid_shape[0]} x {data.tunnel.grid_shape[1]} x "
                 f"{data.tunnel.grid_shape[2]} ({data.tunnel.cell_count:,} cells)"),
        ("Preset", f"{data.preset.name} ({data.preset.cells_streamwise} cells, "
                   f"{data.steps} steps run)"),
    ]
    return rows


def _cover_figure(data: ReportData):
    plt = _plt()
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.5, 0.965, f"S-Stream report: {data.model_name or 'model'}",
             ha="center", fontsize=18, fontweight="bold")
    fig.text(0.5, 0.935, "3D model as placed in the tunnel",
             ha="center", fontsize=11, color="#666666")

    ax3d = fig.add_axes([0.06, 0.34, 0.88, 0.55], projection="3d")
    _draw_mesh_view(ax3d, data, elev=25, azim=-60)

    ax_stats = fig.add_axes([0.08, 0.04, 0.84, 0.26])
    ax_stats.axis("off")
    y = 0.95
    for key, value in _cover_stats_rows(data):
        ax_stats.text(0.0, y, key, fontsize=10, fontweight="bold", va="top")
        ax_stats.text(0.38, y, str(value), fontsize=10, va="top")
        y -= 0.085
    return fig


def _orientations_figure(data: ReportData):
    plt = _plt()
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.5, 0.965, f"S-Stream report: {data.model_name or 'model'}",
             ha="center", fontsize=16, fontweight="bold")
    fig.text(0.5, 0.935, "Model orientations", ha="center", fontsize=11,
             color="#666666")
    views = [
        ("Isometric", 25, -60),
        ("Front", 5, -90),
        ("Side", 5, 0),
        ("Top", 85, -90),
    ]
    for i, (label, elev, azim) in enumerate(views):
        ax = fig.add_axes([0.06 + (i % 2) * 0.47, 0.52 - (i // 2) * 0.48,
                           0.40, 0.40], projection="3d")
        _draw_mesh_view(ax, data, elev=elev, azim=azim)
        ax.set_title(label, fontsize=12, pad=6)
    return fig


def _figure_specs(data: ReportData):
    specs = []
    if _cover_mesh(data) is not None:
        specs += [
            ("cover_3d", lambda: _cover_figure(data)),
            ("orientations", lambda: _orientations_figure(data)),
        ]
    specs += [
        ("00_summary", lambda: _summary_figure(data)),
        ("01_setup", lambda: _setup_figure(data)),
        ("02_forces", lambda: _forces_figure(data)),
        ("03_slices", lambda: _slice_figure(data)),
        ("04_streamlines_top", lambda: _streamline_figure(data, "top")),
        ("05_streamlines_side", lambda: _streamline_figure(data, "side")),
        ("06_streamlines_front", lambda: _streamline_figure(data, "front")),
        ("99_limitations", lambda: _limitations_figure(data)),
    ]
    return specs


def write_report(
    result,
    out_dir: str | Path,
    model_name: str = "",
    save_figures: bool = True,
    save_pdf: bool = True,
) -> dict[str, str]:
    """Write PNG figures and/or ``report.pdf`` for a finished solve."""
    data = result if isinstance(result, ReportData) else ReportData.from_result(result, model_name=model_name)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    if save_figures:
        fig_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, str] = {}
    pdf = None
    if save_pdf:
        from matplotlib.backends.backend_pdf import PdfPages

        pdf = PdfPages(out / "report.pdf")

    try:
        for name, make_fig in _figure_specs(data):
            fig = make_fig()
            if save_figures:
                png = fig_dir / f"{name}.png"
                fig.savefig(png, dpi=160, bbox_inches="tight")
                paths[name] = str(png)
            if pdf is not None:
                pdf.savefig(fig)
            _plt().close(fig)
        if pdf is not None:
            paths["pdf"] = str(out / "report.pdf")
    finally:
        if pdf is not None:
            pdf.close()

    if save_figures:
        paths["figures_dir"] = str(fig_dir)
    return paths
