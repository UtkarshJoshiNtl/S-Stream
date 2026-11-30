"""Matplotlib-only report figures and PDF for a finished solve.

This module deliberately avoids PyVista/VTK: it reads the numpy fields already
stored on :class:`sstream.pipeline.SolveResult` and draws 2D slices, silhouettes,
force traces, and slice streamlines.  Nothing here runs the solver or imports a
GUI toolkit.
"""

from __future__ import annotations

import datetime
import functools
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import fields
from .lattice import TAU_MIN, LatticeUnits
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
    blockage: float = 0.0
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
            blockage=float(getattr(result, "blockage", 0.0)),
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


def _fmt_duration(seconds: float) -> str:
    """Human-readable elapsed time: '63.6 s', '12 min', '2 h 41 min'."""
    if seconds < 90:
        return f"{seconds:.1f} s"
    minutes = seconds / 60.0
    if minutes < 90:
        return f"{minutes:.0f} min"
    hours = int(minutes // 60)
    rem = int(round(minutes - 60 * hours))
    return f"{hours} h {rem:02d} min" if rem else f"{hours} h"


# ---------------------------------------------------------------------------
# PDF layout
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _code_version() -> str:
    """Short git revision of the repo, for the page footer."""
    root = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    try:
        from importlib.metadata import version

        return version("sstream-studio")
    except Exception:
        return "unknown"


def _footer(fig, data: ReportData) -> None:
    settings = (
        f"preset={data.preset.name}  grid={data.tunnel.grid_shape}  "
        f"tau={data.units.tau:.3f}  u={data.units.u_lattice:.3f}  "
        f"Cs={data.units.smagorinsky:.2f}  steps={data.steps}"
    )
    fig.text(
        0.5,
        0.012,
        f"{settings}   |   rev {_code_version()}   |   "
        f"{datetime.date.today().isoformat()}",
        ha="center",
        fontsize=7,
        color="#555555",
    )


def _rho_ref(data: ReportData) -> float:
    """Mean density on the upstream probe plane, the Cp reference."""
    probe_x = int(np.clip(data.freestream_probe_x, 0, data.density.shape[0] - 1))
    probe_density = data.density[probe_x]
    probe_fluid = probe_density[~data.solid[probe_x]]
    if probe_fluid.size:
        return float(probe_fluid.mean())
    return float(probe_density.mean())


def _slice_arrays(data: ReportData, view: str) -> dict:
    """All 2D fields for one orthographic slice, before cropping."""
    tunnel = data.tunnel
    planes = _body_planes(data)
    x, y, z = _cell_centers(tunnel)
    if view == "top":
        k = planes["top"]
        vel = data.velocity[:, :, k, :]
        solid = data.solid[:, :, k]
        dens = data.density[:, :, k]
        dye = data.dye[:, :, k]
        vort = np.linalg.norm(data.vorticity[:, :, k, :], axis=-1)
        coords = (x, y)
        extent = (tunnel.x_min, tunnel.x_max, tunnel.y_min, tunnel.y_max)
        comp = (0, 1)
        xlabel, ylabel = "x (m)", "y (m)"
        title = f"top view, z={z[k]:.2f} m"
    elif view == "side":
        j = planes["side"]
        vel = data.velocity[:, j, :, :]
        solid = data.solid[:, j, :]
        dens = data.density[:, j, :]
        dye = data.dye[:, j, :]
        vort = np.linalg.norm(data.vorticity[:, j, :, :], axis=-1)
        coords = (x, z)
        extent = (tunnel.x_min, tunnel.x_max, tunnel.z_min, tunnel.z_max)
        comp = (0, 2)
        xlabel, ylabel = "x (m)", "z (m)"
        title = f"side view, y={y[j]:.2f} m"
    elif view == "front":
        i = planes["front"]
        vel = data.velocity[i, :, :, :]
        solid = data.solid[i, :, :]
        dens = data.density[i, :, :]
        dye = data.dye[i, :, :]
        vort = np.linalg.norm(data.vorticity[i, :, :, :], axis=-1)
        coords = (y, z)
        extent = (tunnel.y_min, tunnel.y_max, tunnel.z_min, tunnel.z_max)
        comp = (1, 2)
        xlabel, ylabel = "y (m)", "z (m)"
        title = f"front view, x={x[i]:.2f} m"
    else:
        raise ValueError(f"unknown view {view!r}")

    u_inf = _u_inf(data)
    speed = fields.speed(vel) / u_inf
    cp = fields.pressure_coefficient(
        dens, u_inf, reference_density=_rho_ref(data)
    )
    u = vel[..., comp[0]]
    v = vel[..., comp[1]]
    # Zero the velocity inside the solid so streamlines cannot cross it.
    u = np.where(solid, 0.0, u)
    v = np.where(solid, 0.0, v)
    return {
        "x": coords[0],
        "y": coords[1],
        "extent": extent,
        "xlabel": xlabel,
        "ylabel": ylabel,
        "title": title,
        "solid": solid,
        "speed": speed,
        "u": u,
        "v": v,
        "cp": cp,
        "vort": vort,
        "dye": dye,
    }


def _crop_slice(sl: dict, pad_frac: float = 0.6, min_pad: int = 4) -> dict:
    """Crop a slice dict to the solid bounding box plus padding.

    Slice arrays are indexed ``[x, y]`` (axis 0 = sl["x"], axis 1 =
    sl["y"]); imshow/contour/streamplot transpose them for display.
    """
    solid = sl["solid"]
    n0, n1 = solid.shape
    if solid.any():
        i0, i1 = np.where(solid)
        x0, x1 = int(i0.min()), int(i0.max())
        y0, y1 = int(i1.min()), int(i1.max())
    else:
        x0, x1, y0, y1 = 0, n0 - 1, 0, n1 - 1
    pad_x = max(min_pad, int(round(pad_frac * (x1 - x0 + 1))))
    pad_y = max(min_pad, int(round(pad_frac * (y1 - y0 + 1))))
    x0 = max(0, x0 - pad_x)
    x1 = min(n0 - 1, x1 + pad_x)
    y0 = max(0, y0 - pad_y)
    y1 = min(n1 - 1, y1 + pad_y)
    xa = sl["x"][x0 : x1 + 1]
    ya = sl["y"][y0 : y1 + 1]
    extent = (float(xa[0]), float(xa[-1]), float(ya[0]), float(ya[-1]))
    out = dict(sl)
    out["x"] = xa
    out["y"] = ya
    out["extent"] = extent
    for key in ("solid", "speed", "u", "v", "cp", "vort", "dye"):
        out[key] = sl[key][x0 : x1 + 1, y0 : y1 + 1]
    return out


def _symmetric_clim(arr: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> tuple[float, float]:
    """Percentile limits mirrored about zero (for Cp and vorticity)."""
    finite = np.asarray(arr, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return -1.0, 1.0
    a, b = np.percentile(finite, [lo, hi])
    m = max(abs(float(a)), abs(float(b)))
    if not np.isfinite(m) or m <= 0.0:
        m = 1.0
    return -m, m


def _vort_clim(sl: dict) -> tuple[float, float]:
    """0-based limits for a non-negative magnitude field (vorticity)."""
    vals = sl["vort"][~sl["solid"]]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    vmax = float(np.percentile(vals, 99))
    if not np.isfinite(vmax) or vmax <= 0.0:
        vmax = 1.0
    return 0.0, vmax


def _running_stats(y: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Running mean/std over a centred window, without zero-padded edges."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    t = y - y.mean()
    c1 = np.concatenate([[0.0], np.cumsum(t)])
    c2 = np.concatenate([[0.0], np.cumsum(t * t)])
    i = np.arange(n)
    lo = np.clip(i - win // 2, 0, n)
    hi = np.clip(i + win // 2 + 1, 0, n)
    cnt = hi - lo
    m = (c1[hi] - c1[lo]) / cnt
    v = (c2[hi] - c2[lo]) / cnt - m * m
    return m + y.mean(), np.sqrt(np.clip(v, 0.0, None))


def _convergence(data: ReportData) -> bool | None:
    """Trace-based convergence check, used when the solver recorded none."""
    n = len(data.cd_trace)
    if n < 20:
        return None
    x = np.asarray(
        data.sample_steps if len(data.sample_steps) == n else np.arange(n),
        dtype=float,
    )
    per_ft = _flow_through_steps(data)
    if per_ft <= 0:
        return None
    w = data.cd_trace[x >= x[-1] - 2 * per_ft]
    if w.size < 10:
        return None
    half = w.size // 2
    drift = abs(float(w[:half].mean()) - float(w[half:].mean())) / max(
        abs(float(w.mean())), 1e-12
    )
    return drift < 0.01


def _draw_solid(ax, sl: dict) -> None:
    """Opaque grey solid with a dark outline, drawn last.

    Only solid cells are painted (the masked background stays transparent) so
    the field image underneath remains visible everywhere else.
    """
    solid = sl["solid"].T
    solid_t = np.ma.masked_where(~solid, solid.astype(float))
    ax.imshow(
        solid_t,
        origin="lower",
        extent=sl["extent"],
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        zorder=5,
    )
    ax.contour(
        sl["x"],
        sl["y"],
        solid.astype(float),
        levels=[0.5],
        colors="#222222",
        linewidths=0.6,
        zorder=6,
    )


def _flow_arrow(ax, sl: dict) -> None:
    x0, x1, y0, y1 = sl["extent"]
    w, h = x1 - x0, y1 - y0
    ax.annotate(
        "",
        xy=(x0 + 0.10 * w, y1 - 0.10 * h),
        xytext=(x0 + 0.02 * w, y1 - 0.10 * h),
        arrowprops=dict(arrowstyle="-|>", color="white", lw=1.6),
        zorder=7,
    )
    ax.text(
        x0 + 0.02 * w,
        y1 - 0.16 * h,
        "U_inf",
        color="white",
        fontsize=7,
        ha="left",
        va="top",
        zorder=7,
    )


def _scale_bar(ax, sl: dict) -> None:
    x0, x1, y0, y1 = sl["extent"]
    w = x1 - x0
    # Nice 1-2-5 length covering about a fifth of the view.
    raw = w / 5.0
    mag = 10.0 ** np.floor(np.log10(raw))
    nice = raw / mag
    length = (1.0 if nice < 1.5 else 2.0 if nice < 3.5 else 5.0) * mag
    length = min(length, w * 0.5)
    x_start = x0 + 0.04 * w
    y_pos = y0 + 0.06 * (y1 - y0)
    ax.plot([x_start, x_start + length], [y_pos, y_pos], color="white", lw=2.0, zorder=7)
    ax.plot(
        [x_start, x_start, x_start + length, x_start + length],
        [y_pos - 0.004 * (y1 - y0)] * 2 + [y_pos + 0.004 * (y1 - y0)] * 2,
        color="white",
        lw=2.0,
        zorder=7,
    )
    ax.text(
        x_start + length / 2,
        y_pos + 0.012 * (y1 - y0),
        f"{length:g} m",
        color="white",
        fontsize=7,
        ha="center",
        va="bottom",
        zorder=7,
    )


def _field_imshow(ax, sl: dict, arr: np.ndarray, cmap: str, clim, title: str, cbar_label: str):
    masked = np.ma.masked_where(sl["solid"], arr)
    im = ax.imshow(
        masked.T,
        origin="lower",
        extent=sl["extent"],
        cmap=cmap,
        vmin=clim[0],
        vmax=clim[1],
        interpolation="bilinear",
    )
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(sl["xlabel"], fontsize=8)
    ax.set_ylabel(sl["ylabel"], fontsize=8)
    _draw_solid(ax, sl)
    _flow_arrow(ax, sl)
    _scale_bar(ax, sl)
    return im, cbar_label


def _page_summary(data: ReportData):
    plt = _plt()
    fig = plt.figure(figsize=(8.5, 11), layout="constrained")
    fig.text(0.5, 0.965, data.model_name or "model",
             ha="center", fontsize=17, fontweight="bold")

    gs = fig.add_gridspec(
        3, 2, height_ratios=[1.0, 0.35, 1.0],
        left=0.06, right=0.97, top=0.90, bottom=0.07,
        hspace=0.28, wspace=0.14,
    )

    # Isometric thumbnail (left) and hero vorticity (right), top row.
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    if not _draw_mesh_view(ax3d, data, elev=25, azim=-60):
        ax3d.text2D(0.5, 0.5, "no mesh", transform=ax3d.transAxes, ha="center")
    ax3d.set_title("Model in tunnel", fontsize=10)

    hero = _crop_slice(_slice_arrays(data, "top"), pad_frac=0.8)
    axh = fig.add_subplot(gs[0, 1])
    vort_clim = _vort_clim(hero)
    im, _ = _field_imshow(
        axh, hero, hero["vort"], "magma", vort_clim,
        f"Vorticity magnitude, {hero['title']}", "|omega|",
    )
    fig.colorbar(im, ax=axh, shrink=0.8, pad=0.02, label="|omega|")

    # Warnings as coloured chips: red = invalid result, amber = caveat.
    # Every warning is shown, wrapped over as many lines as it needs.
    invalid_keys = ("non-finite", "not meaningful", "unstable", "nan")
    chips = list(data.warnings)
    if chips:
        axw = fig.add_subplot(gs[1, :])
        axw.axis("off")
        y = 0.97
        for w in chips:
            invalid = any(k in w.lower() for k in invalid_keys) or data.cd < 0.0
            color = "#b00020" if invalid else "#b35900"
            wrapped = _wrap(w, width=110)
            axw.text(0.0, y, "■", fontsize=7, color=color, va="top")
            for j, line in enumerate(wrapped):
                axw.text(0.02, y - j * 0.16, line, fontsize=6.5, va="top", color="#333333")
            y -= 0.16 * len(wrapped) + 0.05
            if y < 0.05:
                axw.text(0.02, y, "…", fontsize=6.5, va="top", color="#333333")
                break

    # Results box (bottom right; the force thumbnail moved to page 4 only).
    axr = fig.add_subplot(gs[2, 1])
    axr.axis("off")
    conv = data.converged if data.converged is not None else _convergence(data)
    if conv is True:
        badge, badge_color = "CONVERGED", "#1a7f37"
    elif conv is False:
        badge, badge_color = "NOT CONVERGED", "#b35900"
    else:
        badge, badge_color = "NOT CHECKED", "#6a737d"
    unphysical = data.cd < 0.0
    # Cd is the headline number: large type, badge beside it, blockage next
    # to it (amber above 10%) because confinement is the largest known bias.
    axr.text(0.0, 0.94, "Cd", fontsize=10, fontweight="bold", va="top")
    axr.text(0.0, 0.80, f"{data.cd:.3g}", fontsize=22, fontweight="bold", va="top")
    axr.text(
        0.0, 0.64, f"± {data.cd_std:.3g}  (mean ± std, last 2 flow-throughs)",
        fontsize=8, va="top", color="#555555",
    )
    axr.text(
        0.55, 0.94, badge, fontsize=11, fontweight="bold", color="white",
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_color, edgecolor="none"),
    )
    if unphysical:
        axr.text(
            0.55, 0.80, "UNPHYSICAL: Cd < 0 — check setup", fontsize=9,
            fontweight="bold", color="white", ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#b00020", edgecolor="none"),
        )
    lines = [
        ("CdA", f"{data.cd * data.reference_area:.3g} m²" if data.reference_area else "n/a"),
        ("Re effective", f"{_effective_reynolds(data):.3g} (simulated)"),
        ("Re requested", f"{data.fluid.reynolds:.3g} (not simulated)"),
        ("Blockage", f"{data.blockage:.1%}" if data.blockage else "n/a"),
    ]
    y = 0.48
    for key, value in lines:
        color = "#b35900" if key == "Blockage" and data.blockage > 0.10 else "black"
        axr.text(0.0, y, key, fontsize=10, fontweight="bold", va="top")
        axr.text(0.38, y, value, fontsize=10, va="top", color=color)
        y -= 0.13

    # Settings table (left, below thumbnail).
    axs = fig.add_subplot(gs[2, 0])
    axs.axis("off")
    rows = [
        ("Model", data.model_name or "unknown"),
        ("Tunnel", f"{data.tunnel.length:.2f} x {data.tunnel.width:.2f} x "
                   f"{data.tunnel.height:.2f} m"),
        ("Grid", f"{data.tunnel.grid_shape[0]} x {data.tunnel.grid_shape[1]} x "
                 f"{data.tunnel.grid_shape[2]} ({data.tunnel.cell_count:,} cells)"),
        ("Preset", f"{data.preset.name} ({data.steps} steps run)"),
        ("Lattice", f"u={data.units.u_lattice:.3f}, tau={data.units.tau:.4f}, "
                    f"Cs={data.units.smagorinsky:.2f}"),
        ("dx / dt", f"{data.units.dx:.4g} m / {data.units.dt:.4g} s"),
        ("Device", data.device),
        ("Elapsed", _fmt_duration(data.elapsed)),
        ("Speed", f"{data.tunnel.cell_count * data.steps / max(data.elapsed, 1e-9) / 1e6:.1f} MLUPs"),
    ]
    y = 0.97
    for key, value in rows:
        axs.text(0.0, y, key, fontsize=8.5, fontweight="bold", va="top")
        axs.text(0.34, y, str(value), fontsize=8.5, va="top")
        y -= 0.105

    _footer(fig, data)
    return fig


def _flow_through_steps(data: ReportData) -> float:
    """Steps per tunnel flow-through, for window marking."""
    dt = data.units.dt
    if dt <= 0:
        return 0.0
    return data.tunnel.length / (data.fluid.speed * dt)


def _page_fields(data: ReportData):
    plt = _plt()
    fig = plt.figure(figsize=(8.5, 11), layout="constrained")
    fig.text(0.5, 0.965, f"{data.model_name or 'model'} — fields",
             ha="center", fontsize=15, fontweight="bold")

    slices = {v: _crop_slice(_slice_arrays(data, v)) for v in ("top", "side", "front")}
    hero = slices["top"]

    # 2x2 field panels on the body midplane (top view).
    panels = [
        ("speed", "viridis", _clim(hero["speed"]), "U/U_inf", "Velocity magnitude"),
        ("cp", "RdBu_r", _symmetric_clim(hero["cp"]), "Cp", "Pressure coefficient"),
        ("vort", "magma", _vort_clim(hero), "|omega|", "Vorticity magnitude"),
        ("dye", "inferno", (0.0, 1.0), "dye", "Dye"),
    ]
    gs = fig.add_gridspec(
        2, 2, left=0.07, right=0.97, top=0.90, bottom=0.08,
        hspace=0.38, wspace=0.30,
    )
    for idx, (key, cmap, clim, cbl, title) in enumerate(panels):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        im, _ = _field_imshow(ax, hero, hero[key], cmap, clim, f"{title} ({hero['title']})", cbl)
        fig.colorbar(im, ax=ax, shrink=0.75, pad=0.03, label=cbl)

    _footer(fig, data)
    return fig


def _page_streamlines(data: ReportData):
    plt = _plt()
    fig = plt.figure(figsize=(8.5, 11), layout="constrained")
    fig.text(0.5, 0.965, f"{data.model_name or 'model'} — streamlines",
             ha="center", fontsize=15, fontweight="bold")

    slices = {v: _crop_slice(_slice_arrays(data, v)) for v in ("top", "side", "front")}
    # Top and side share the streamwise axis: use the union of their cropped
    # x extents so the shared axis never clips either panel.
    x_lo = min(slices["top"]["extent"][0], slices["side"]["extent"][0])
    x_hi = max(slices["top"]["extent"][1], slices["side"]["extent"][1])
    for v in ("top", "side"):
        e = slices[v]["extent"]
        slices[v]["extent"] = (x_lo, x_hi, e[2], e[3])
    # One shared speed range and levels for all three views, with
    # extend="both" so nothing outside the percentile range stays white.
    all_speed = np.concatenate([s["speed"].ravel() for s in slices.values()])
    lo, hi = _clim(all_speed)
    levels = np.linspace(lo, hi, 15)

    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0],
        left=0.07, right=0.97, top=0.90, bottom=0.08,
        hspace=0.32, wspace=0.22,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_side = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_front = fig.add_subplot(gs[:, 1])
    axes = {"top": ax_top, "side": ax_side, "front": ax_front}

    cf = None
    for view, ax in axes.items():
        sl = slices[view]
        masked = np.ma.masked_where(sl["solid"], sl["speed"])
        cf = ax.contourf(sl["x"], sl["y"], masked.T, levels=levels,
                         extend="both", cmap="viridis", alpha=0.8)
        ax.streamplot(sl["x"], sl["y"], sl["u"].T, sl["v"].T,
                      color="white", linewidth=0.5, density=1.3, arrowsize=0.7)
        ax.set_xlim(sl["extent"][0], sl["extent"][1])
        ax.set_ylim(sl["extent"][2], sl["extent"][3])
        ax.set_xlabel(sl["xlabel"], fontsize=8)
        ax.set_ylabel(sl["ylabel"], fontsize=8)
        ax.set_title(f"Streamlines, {sl['title']}", fontsize=9)
        ax.set_aspect("equal", adjustable="box")
        _draw_solid(ax, sl)
        _flow_arrow(ax, sl)
        _scale_bar(ax, sl)
    # One shared colourbar for all three views, attached to the right column.
    fig.colorbar(cf, ax=[ax_top, ax_side, ax_front], shrink=0.85, pad=0.02,
                 label="U/U_inf")

    _footer(fig, data)
    return fig


def _page_convergence(data: ReportData):
    plt = _plt()
    fig = plt.figure(figsize=(8.5, 11), layout="constrained")
    fig.text(0.5, 0.965, f"{data.model_name or 'model'} — convergence",
             ha="center", fontsize=15, fontweight="bold")

    n = len(data.cd_trace)
    if n == 0:
        ax = fig.add_subplot()
        ax.text(0.5, 0.5, "no force samples", ha="center", va="center")
        _footer(fig, data)
        return fig

    x = data.sample_steps if len(data.sample_steps) == n else np.arange(n)
    per_ft = _flow_through_steps(data)

    def _plot_trace(ax, trace, mean, std, color, label):
        ax.plot(x, trace, lw=0.6, color=color, alpha=0.6, label=f"{label} (samples)")
        # Running mean and +/- std band over a window of ~1/20 of the trace.
        win = max(5, n // 20)
        if n >= win:
            run_mean, run_std = _running_stats(trace, win)
            ax.plot(x, run_mean, lw=1.4, color="black", label=f"{label} running mean")
            ax.fill_between(x, run_mean - run_std, run_mean + run_std,
                            color=color, alpha=0.2, label=f"{label} ±1σ (running)")
        ax.axhline(mean, color="tab:red", lw=0.9, ls="--",
                   label=f"{label} window mean {mean:.3g}")
        if std:
            ax.axhspan(mean - std, mean + std, color="tab:red", alpha=0.08)
        # A flat trace tells the reader nothing at full scale: zoom to
        # mean ± max(5σ, 1% of |mean|) and print the relative std.
        if n and std and abs(mean) > 0 and np.ptp(trace) < 0.1 * abs(mean):
            span = max(5.0 * std, 0.01 * abs(mean))
            ax.set_ylim(mean - span, mean + span)
            ax.text(
                0.02, 0.03,
                f"std {std:.2g} ({100 * std / abs(mean):.3g}%)",
                transform=ax.transAxes, fontsize=7, color="#555555",
            )
        if per_ft:
            win_start = x[-1] - 2 * per_ft
            ax.axvspan(win_start, x[-1], color="grey", alpha=0.18,
                       label="averaging window (last 2 flow-throughs)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=7)

    gs = fig.add_gridspec(
        2, 1, left=0.10, right=0.97, top=0.90, bottom=0.08, hspace=0.34,
    )
    ax1 = fig.add_subplot(gs[0])
    _plot_trace(ax1, data.cd_trace, data.cd, data.cd_std, "tab:blue", "Cd")
    ax1.set_title("Drag coefficient history", fontsize=10)
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    _plot_trace(ax2, data.cl_trace, data.cl, data.cl_std, "tab:green", "Cl (+z)")
    ax2.set_title("Vertical force coefficient (Cl, +z) history", fontsize=10)
    ax2.set_xlabel("step")

    _footer(fig, data)
    return fig


def _fit_paragraphs(ax, paragraphs: list[str], y_start: float, y_floor: float,
                    box_inches: float, box_height_inches: float,
                    fonts=(9.0, 8.0, 7.0, 6.0)) -> None:
    """Draw wrapped paragraphs, shrinking the font until they fit above y_floor.

    Row pitch is computed in inches (about 1.25 line heights) and converted to
    axes units via ``box_height_inches``, so text never falls below ~6 pt.
    """
    for fs in fonts:
        chars = max(20, int(box_inches / (fs / 72.0 * 0.55)))
        pitch = fs / 72.0 * 1.25
        step = pitch / box_height_inches
        gap = 0.35 * pitch / box_height_inches
        wrapped = [_wrap(p, width=chars) for p in paragraphs]
        height = sum(len(w) for w in wrapped) * step + (len(paragraphs) - 1) * gap
        if y_start - height >= y_floor:
            y = y_start
            for ws in wrapped:
                for w in ws:
                    ax.text(0.0, y, w, fontsize=fs, va="top", color="#333333")
                    y -= step
                y -= gap
            return
    # Fallback: smallest font, truncate with an ellipsis if still too tall.
    fs = fonts[-1]
    chars = max(20, int(box_inches / (fs / 72.0 * 0.55)))
    pitch = fs / 72.0 * 1.25
    step = pitch / box_height_inches
    gap = 0.35 * pitch / box_height_inches
    y = y_start
    for p in paragraphs:
        for w in _wrap(p, width=chars):
            if y - step < y_floor:
                ax.text(0.0, y, "…", fontsize=fs, va="top", color="#333333")
                return
            ax.text(0.0, y, w, fontsize=fs, va="top", color="#333333")
            y -= step
        y -= gap


def _crop_mask2d(mask2d: np.ndarray, extent, pad_frac: float = 0.35):
    """Crop a 2D boolean mask to its bounding box plus padding."""
    n0, n1 = mask2d.shape
    if mask2d.any():
        i0, i1 = np.where(mask2d)
        x0, x1 = int(i0.min()), int(i0.max())
        y0, y1 = int(i1.min()), int(i1.max())
    else:
        x0, x1, y0, y1 = 0, n0 - 1, 0, n1 - 1
    pad_x = max(2, int(round(pad_frac * (x1 - x0 + 1))))
    pad_y = max(2, int(round(pad_frac * (y1 - y0 + 1))))
    x0 = max(0, x0 - pad_x)
    x1 = min(n0 - 1, x1 + pad_x)
    y0 = max(0, y0 - pad_y)
    y1 = min(n1 - 1, y1 + pad_y)
    xa = np.linspace(extent[0], extent[1], n0)[x0 : x1 + 1]
    ya = np.linspace(extent[2], extent[3], n1)[y0 : y1 + 1]
    cropped = mask2d[x0 : x1 + 1, y0 : y1 + 1]
    cext = (float(xa[0]), float(xa[-1]), float(ya[0]), float(ya[-1]))
    return cropped, cext


def _page_setup(data: ReportData):
    plt = _plt()
    fig = plt.figure(figsize=(8.5, 11), layout="constrained")
    fig.text(0.5, 0.965, f"{data.model_name or 'model'} — setup",
             ha="center", fontsize=15, fontweight="bold")

    gs = fig.add_gridspec(
        3, 3, height_ratios=[0.85, 1.15, 1.7],
        left=0.06, right=0.97, top=0.90, bottom=0.07,
        hspace=0.35, wspace=0.18,
    )

    # Silhouette row: top / side / front voxel masks, cropped to the body.
    solid = data.solid
    tunnel = data.tunnel
    views = [
        ("Top", solid.any(axis=2), (tunnel.x_min, tunnel.x_max, tunnel.y_min, tunnel.y_max), "x (m)", "y (m)"),
        ("Side", solid.any(axis=1), (tunnel.x_min, tunnel.x_max, tunnel.z_min, tunnel.z_max), "x (m)", "z (m)"),
        ("Front", solid.any(axis=0), (tunnel.y_min, tunnel.y_max, tunnel.z_min, tunnel.z_max), "y (m)", "z (m)"),
    ]
    for i, (label, mask2d, extent, xl, yl) in enumerate(views):
        cropped, cext = _crop_mask2d(mask2d, extent)
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(cropped.T.astype(float), origin="lower", extent=cext,
                  cmap="gray_r", interpolation="nearest")
        ax.set_title(f"{label} silhouette", fontsize=9)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.set_aspect("equal", adjustable="box")

    # One isometric 3D view (left) and mesh stats (right, two columns wide).
    ax3d = fig.add_subplot(gs[1, 0], projection="3d")
    if not _draw_mesh_view(ax3d, data, elev=25, azim=-60):
        ax3d.text2D(0.5, 0.5, "no mesh", transform=ax3d.transAxes, ha="center")
    ax3d.set_title("Model in tunnel", fontsize=9, pad=2)

    stats = data.mesh_stats or {}
    volume = stats.get("volume")
    volume_label = "Volume (m³)"
    if volume is None and stats.get("voxel_volume_m3") is not None:
        volume = stats.get("voxel_volume_m3")
        volume_label = "Volume, voxel (m³)"
    blockage = data.blockage or (
        data.reference_area / (data.tunnel.width * data.tunnel.height)
        if data.reference_area
        else None
    )
    axs = fig.add_subplot(gs[1, 1:])
    axs.axis("off")
    axs.text(0.0, 0.97, "Mesh", fontsize=11, fontweight="bold", va="top")
    stat_rows = [
        ("Vertices", stats.get("vertices", "n/a")),
        ("Faces", stats.get("faces", "n/a")),
        ("Watertight", "Yes" if stats.get("watertight") else "No"),
        ("Placed area (m²)", _fmt_stat(stats.get("placed_surface_area_m2"))),
        (volume_label, _fmt_stat(volume)),
        ("Extents (x,y,z)", _fmt_stat(stats.get("extents"))),
        ("Solid cells", f"{int(data.solid.sum()):,}"),
        ("Blockage", f"{blockage:.1%}" if blockage is not None else "n/a"),
    ]
    y = 0.82
    for key, value in stat_rows:
        axs.text(0.0, y, key, fontsize=8, fontweight="bold", va="top")
        axs.text(0.42, y, str(value), fontsize=8, va="top")
        y -= 0.105

    # Limitations: full width at the bottom, readable size.
    axl = fig.add_subplot(gs[2, :])
    axl.axis("off")
    axl.text(0.0, 0.97, "Limitations", fontsize=11, fontweight="bold", va="top")
    lim_lines = [
        "Low-Reynolds comparison only; not validated for vehicle-scale or high-Re flow.",
        "Geometry is voxelized: thin features are lost and surfaces stair-step.",
        "Cd/Cl are indicative for shape/orientation comparison, not absolute drag.",
        "Blockage is reported but not corrected; walls are free-slip by default.",
        "Streamlines are 2D slice streamlines, not 3D pathlines.",
        "The moving floor (--moving-floor) can be unstable for floor-mounted bodies.",
    ]
    if data.units.viscosity_clamped:
        lim_lines.append(
            f"tau fixed at {data.units.tau:.4g} (stability floor {TAU_MIN}); "
            "the requested viscosity is not simulated."
        )
    _fit_paragraphs(axl, lim_lines, y_start=0.80, y_floor=0.06,
                    box_inches=7.7, box_height_inches=3.9)

    _footer(fig, data)
    return fig


def _pdf_pages(data: ReportData):
    return [
        _page_summary(data),
        _page_fields(data),
        _page_streamlines(data),
        _page_convergence(data),
        _page_setup(data),
    ]


def write_report(
    result,
    out_dir: str | Path,
    model_name: str = "",
    save_pdf: bool = True,
) -> dict[str, str]:
    """Write ``report.pdf`` for a finished solve."""
    data = result if isinstance(result, ReportData) else ReportData.from_result(result, model_name=model_name)
    import os
    if os.environ.get("SSTREAM_DUMP_DATA"):
        np.savez(
            os.environ["SSTREAM_DUMP_DATA"],
            velocity=data.velocity, density=data.density,
            vorticity=data.vorticity, dye=data.dye, solid=data.solid,
            cd_trace=data.cd_trace, cl_trace=data.cl_trace,
            sample_steps=data.sample_steps,
            freestream_lattice=data.freestream_lattice,
            freestream_probe_x=data.freestream_probe_x,
            cd=data.cd, cl=data.cl, cl_amplitude=data.cl_amplitude,
            cd_std=data.cd_std, cl_std=data.cl_std,
            reference_area=data.reference_area, blockage=data.blockage,
            steps=data.steps, elapsed=data.elapsed, device=data.device,
        )
    if os.environ.get("SSTREAM_DUMP_REPORT"):
        import pickle

        with open(os.environ["SSTREAM_DUMP_REPORT"], "wb") as fh:
            pickle.dump(data, fh)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, str] = {}
    pdf = None
    if save_pdf:
        from matplotlib.backends.backend_pdf import PdfPages

        pdf = PdfPages(out / "report.pdf")

    try:
        if pdf is not None:
            for fig in _pdf_pages(data):
                pdf.savefig(fig)
                _plt().close(fig)
            paths["pdf"] = str(out / "report.pdf")
    finally:
        if pdf is not None:
            pdf.close()

    return paths
