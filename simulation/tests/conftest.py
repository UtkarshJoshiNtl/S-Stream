import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest


@pytest.fixture(scope="session", autouse=True)
def _ensure_test_assets():
    """Generate the analytic STL set once per session if it is missing.

    The meshes are gitignored build artifacts produced by
    ``scripts/generate_models.py``; tests must not depend on any
    third-party model files.
    """
    import subprocess

    assets = ROOT / "assets" / "3d-files"
    needed = ["sphere.stl", "cylinder.stl", "ahmed_box.stl"]
    if all((assets / name).exists() for name in needed):
        return
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_models.py")],
        check=True,
        cwd=ROOT,
    )


@pytest.fixture(scope="session")
def tiny_result():
    """One small, complete solve shared by the pipeline and visual tests."""
    from sstream.pipeline import SolvePlan, run_case
    from sstream.preview import RunPreset
    from sstream.schema import FluidSpec, TunnelSpec
    from sstream.voxelize import VoxelResult

    tunnel = TunnelSpec(cells_streamwise=48)
    shape = tunnel.grid_shape
    x, y, z = np.indices(shape)
    solid = (
        (x - shape[0] * 0.35) ** 2
        + (y - shape[1] * 0.5) ** 2
        + (z - shape[2] * 0.45) ** 2
    ) < (min(shape) * 0.18) ** 2
    mask = VoxelResult(
        solid=solid,
        boundary=solid,
        origin=tunnel.grid_origin,
        spacing=tunnel.grid_spacing,
        dimensions=shape,
    )
    plan = SolvePlan(
        mask=mask,
        tunnel=tunnel,
        fluid=FluidSpec(),
        preset=RunPreset("Test", 48, 640, "pipeline test"),
    )
    return run_case(plan)


# --- Live progress meter -------------------------------------------------
# Prints one line per finished test: [done/total] pct% nodeid ... STATUS.
# Hook-level prints bypass pytest's per-test output capture, so the meter
# updates in the terminal while the suite runs.
_progress = {"done": 0, "total": 0}


def pytest_collection_finish(session):
    _progress["total"] = len(session.items)
    _progress["done"] = 0


def pytest_runtest_logreport(report):
    if report.when != "call":
        return
    _progress["done"] += 1
    total = _progress["total"]
    if total <= 0:
        return
    pct = 100.0 * _progress["done"] / total
    if report.passed:
        status = "PASSED"
    elif report.failed:
        status = "FAILED"
    elif report.skipped:
        status = "SKIPPED"
    else:
        status = "DONE"
    print(
        f"[{_progress['done']:>3}/{total}] {pct:5.1f}%  {report.nodeid}  ...  {status}",
        flush=True,
    )
