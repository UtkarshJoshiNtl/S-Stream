from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sstream import reporting
from sstream.lattice import LatticeUnits
from sstream.pipeline import export_force_csv
from sstream.preview import RunPreset
from sstream.reporting import ReportData, write_report
from sstream.schema import FluidSpec, TunnelSpec


def _report_data() -> ReportData:
    tunnel = TunnelSpec(length=6.0, width=1.8, height=1.2, cells_streamwise=24)
    nx, ny, nz = tunnel.grid_shape
    velocity = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    velocity[..., 0] = 0.05
    velocity[..., 1] = 0.004 * np.sin(np.arange(nx, dtype=np.float32)[:, None, None] * 0.4)
    density = np.ones((nx, ny, nz), dtype=np.float32)
    vorticity = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    dye = np.zeros((nx, ny, nz), dtype=np.float32)
    solid = np.zeros((nx, ny, nz), dtype=bool)
    solid[nx // 4 : 3 * nx // 4, ny // 3 : 2 * ny // 3, nz // 3 : 2 * nz // 3] = True
    steps = np.array([10, 20, 30, 40, 50, 60], dtype=int)
    return ReportData(
        tunnel=tunnel,
        fluid=FluidSpec(speed=30.0, kinematic_viscosity=1.5e-5, reference_length=1.2),
        preset=RunPreset("Preview", 24, 100, "test"),
        units=LatticeUnits(dx=tunnel.cell_size, dt=0.01, u_lattice=0.05, tau=0.51),
        velocity=velocity,
        density=density,
        vorticity=vorticity,
        dye=dye,
        solid=solid,
        cd_trace=np.linspace(0.40, 0.50, len(steps)),
        cl_trace=np.linspace(0.01, -0.01, len(steps)),
        sample_steps=steps,
        cd=0.48,
        cl=0.0,
        cl_amplitude=0.02,
        steps=60,
        elapsed=1.0,
        device="cpu",
        model_name="test",
    )


def test_write_report_pdf(tmp_path: Path):
    paths = write_report(_report_data(), tmp_path)
    assert Path(paths["pdf"]).exists()
    assert Path(paths["pdf"]).stat().st_size > 0
    assert not (tmp_path / "figures").exists()


def test_export_force_csv_uses_sample_steps(tmp_path: Path):
    result = SimpleNamespace(
        cd_trace=np.array([0.1, 0.2]),
        cl_trace=np.array([0.0, 0.1]),
        sample_steps=[5, 10],
        cl_amplitude=0.05,
        steps=10,
    )
    path = export_force_csv(result, tmp_path / "force_history.csv")
    lines = path.read_text().strip().splitlines()
    assert lines[0] == "step,cd,cl,cl_amplitude"
    assert lines[1].startswith("5,")
    assert lines[2].startswith("10,")


def _text_artists(fig):
    artists = list(fig.texts)
    for ax in fig.axes:
        artists.extend(ax.texts)
    return artists


def _bbox(fig, text):
    return text.get_window_extent(fig.canvas.get_renderer())


def _overlap_fraction(a, b) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter / max(1e-9, min(a.width * a.height, b.width * b.height))


def test_report_pages_text_stays_inside_and_clear():
    """Every page: no text outside the figure, no two text artists overlap."""
    data = replace(
        _report_data(),
        warnings=[
            "The surface is not watertight; the solid mask is approximate.",
            "Blockage is high; Cd is confinement-biased.",
        ],
        mesh_stats={"vertices": 100, "faces": 200, "watertight": False},
    )
    for page in reporting._pdf_pages(data):
        fig = page
        fig.canvas.draw()
        fb = fig.bbox
        tol = 2.0
        texts = _text_artists(fig)
        for t in texts:
            bb = _bbox(fig, t)
            assert bb.x0 >= fb.x0 - tol and bb.y0 >= fb.y0 - tol, (
                f"text below/left of figure: {t.get_text()!r}"
            )
            assert bb.x1 <= fb.x1 + tol and bb.y1 <= fb.y1 + tol, (
                f"text outside figure: {t.get_text()!r}"
            )
        boxes = [(t.get_text(), _bbox(fig, t)) for t in texts]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                frac = _overlap_fraction(boxes[i][1], boxes[j][1])
                assert frac < 0.25, (
                    f"overlapping text ({frac:.0%}): {boxes[i][0]!r} vs {boxes[j][0]!r}"
                )
        reporting._plt().close(fig)
