"""Smoke test for the benchmark script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_benchmark_runs_and_reports(tmp_path: Path) -> None:
    """The benchmark script runs a tiny case and emits a JSON report."""
    script = Path(__file__).resolve().parent.parent / "benchmarks" / "run_benchmark.py"
    result = subprocess.run(
        [sys.executable, str(script), "--steps", "20", "--device", "cpu", "--json"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    import json

    report = json.loads(result.stdout)
    assert report["steps"] == 20
    assert report["steps_per_second"] > 0.0
    assert report["device"] == "cpu"
    assert "peak_rss_mb" in report
    assert "grid_shape" in report
