from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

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


def test_write_report_figures_and_pdf(tmp_path: Path):
    paths = write_report(_report_data(), tmp_path, save_figures=True, save_pdf=True)
    assert Path(paths["pdf"]).exists()
    assert Path(paths["pdf"]).stat().st_size > 0
    fig_dir = tmp_path / "figures"
    for name in (
        "00_summary",
        "01_setup",
        "02_forces",
        "03_slices",
        "04_streamlines_top",
        "05_streamlines_side",
        "99_limitations",
    ):
        assert (fig_dir / f"{name}.png").exists(), name


def test_write_report_pdf_only(tmp_path: Path):
    paths = write_report(_report_data(), tmp_path, save_figures=False, save_pdf=True)
    assert Path(paths["pdf"]).exists()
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
