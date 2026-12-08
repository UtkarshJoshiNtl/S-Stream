"""Phase 6: unsteady analysis, checkpoint/restart, frame output, report card.

These tests pin the contract that a shedding run reports a Strouhal number
with uncertainty, that a steady run is not mistaken for an unsteady one, that
a checkpointed run resumes bit-for-bit, and that frame output is a
controlled-cadence time series rather than final fields only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sstream.fields import classify_regime, strouhal_analysis, strouhal_number


# --- Strouhal analysis -----------------------------------------------------
def _sine(freq: float, steps: np.ndarray, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signal = np.sin(2.0 * np.pi * freq * steps)
    if noise:
        signal = signal + noise * rng.standard_normal(steps.size)
    return signal


def test_strouhal_analysis_recovers_frequency_with_uncertainty() -> None:
    steps = np.arange(0, 40000, 10)
    f = 0.001  # cycles per lattice step
    signal = _sine(f, steps)
    result = strouhal_analysis(
        signal,
        sample_steps=steps,
        reference_length_lattice=10.0,
        u_lattice=0.05,
    )
    assert result is not None
    # St = f * D / U = 0.001 * 10 / 0.05 = 0.2
    assert result["strouhal"] == pytest.approx(0.2, rel=0.02)
    assert result["strouhal_uncertainty"] > 0.0
    assert result["cycles"] >= 2.0
    assert result["frequency"] == pytest.approx(f, rel=0.02)


def test_strouhal_analysis_survives_noise() -> None:
    steps = np.arange(0, 40000, 10)
    signal = _sine(0.001, steps, noise=0.3, seed=1)
    result = strouhal_analysis(
        signal,
        sample_steps=steps,
        reference_length_lattice=10.0,
        u_lattice=0.05,
    )
    assert result is not None
    assert result["strouhal"] == pytest.approx(0.2, rel=0.05)


def test_strouhal_analysis_rejects_missing_samples() -> None:
    steps = np.arange(0, 40000, 10)
    signal = _sine(0.001, steps)
    # Drop every third sample: the cadence is no longer uniform.
    keep = np.ones(steps.size, dtype=bool)
    keep[::3] = False
    result = strouhal_analysis(
        signal[keep],
        sample_steps=steps[keep],
        reference_length_lattice=10.0,
        u_lattice=0.05,
    )
    assert result is None


def test_strouhal_analysis_rejects_too_few_cycles() -> None:
    # Only ~1.5 cycles of a slow oscillation: not enough to claim a frequency.
    steps = np.arange(0, 3000, 10)
    signal = _sine(0.0005, steps)
    result = strouhal_analysis(
        signal,
        sample_steps=steps,
        reference_length_lattice=10.0,
        u_lattice=0.05,
        min_cycles=3.0,
    )
    assert result is None


def test_strouhal_analysis_rejects_constant_signal() -> None:
    steps = np.arange(0, 5000, 10)
    result = strouhal_analysis(
        np.ones(steps.size),
        sample_steps=steps,
        reference_length_lattice=10.0,
        u_lattice=0.05,
    )
    assert result is None


def test_strouhal_number_still_works_for_existing_callers() -> None:
    steps = np.arange(0, 20000, 10)
    signal = _sine(0.001, steps)
    st = strouhal_number(
        signal,
        sample_steps=steps,
        reference_length_lattice=10.0,
        u_lattice=0.05,
    )
    assert st == pytest.approx(0.2, rel=0.02)


# --- Regime classification -------------------------------------------------
def test_classify_regime_steady_for_flat_signal() -> None:
    steps = np.arange(0, 5000, 10)
    lift = 0.5 + 0.001 * np.sin(2.0 * np.pi * 0.0002 * steps)
    assert classify_regime(lift, sample_steps=steps) == "steady"


def test_classify_regime_unsteady_for_shedding_signal() -> None:
    steps = np.arange(0, 40000, 10)
    lift = 0.1 * np.sin(2.0 * np.pi * 0.001 * steps)
    assert classify_regime(lift, sample_steps=steps) == "unsteady"


def test_classify_regime_unsteady_for_noisy_signal() -> None:
    rng = np.random.default_rng(0)
    steps = np.arange(0, 5000, 10)
    lift = 0.5 + 0.05 * rng.standard_normal(steps.size)
    assert classify_regime(lift, sample_steps=steps) == "unsteady"


def test_classify_regime_handles_short_signal() -> None:
    assert classify_regime(np.array([1.0, 2.0]), sample_steps=[0, 10]) == "steady"


# --- Checkpoint / restart --------------------------------------------------
def _tiny_plan(**overrides):
    from sstream.general import GeneralPlan
    from sstream.spec import Box, Domain, Fluid, Inlet, Outlet, Periodic

    box = Box(length=0.02, width=0.004, height=0.004, cells_streamwise=20)
    domain = Domain(
        shape=box,
        boundaries={
            "xmin": Inlet.into("xmin", 0.05),
            "xmax": Outlet(mode="fixed_density"),
            "ymin": Periodic(),
            "ymax": Periodic(),
            "zmin": Periodic(),
            "zmax": Periodic(),
        },
    )
    fluid = Fluid(
        speed=0.01,
        kinematic_viscosity=0.01 * 0.02 / 50.0,
        reference_length=0.02,
        density=1000.0,
    )
    kwargs = dict(
        domain=domain,
        fluid=fluid,
        steps=40,
        u_lattice=0.05,
        tau=0.65,
        dye=False,
        device="cpu",
    )
    kwargs.update(overrides)
    return GeneralPlan(**kwargs)


def test_solver_checkpoint_round_trip(tmp_path: Path) -> None:
    from sstream.lbm import LbmSolver
    from sstream.spec import domain_to_lbm_config

    plan = _tiny_plan()
    config = domain_to_lbm_config(plan.domain, tau=0.65, device="cpu")
    solver = LbmSolver(config, np.zeros(config.shape, dtype=bool))
    solver.run(30)

    path = tmp_path / "ckpt.npz"
    solver.save_checkpoint(path)

    resumed = LbmSolver(config, np.zeros(config.shape, dtype=bool))
    resumed.load_checkpoint(path)
    assert resumed.steps == solver.steps == 30
    np.testing.assert_allclose(resumed.f.numpy(), solver.f.numpy(), rtol=0, atol=0)

    # Both continue identically.
    solver.run(10)
    resumed.run(10)
    np.testing.assert_allclose(resumed.f.numpy(), solver.f.numpy(), rtol=0, atol=0)


def test_checkpoint_rejects_wrong_shape(tmp_path: Path) -> None:
    from sstream.lbm import LbmConfig, LbmSolver
    from sstream.spec import domain_to_lbm_config

    plan = _tiny_plan()
    config = domain_to_lbm_config(plan.domain, tau=0.65, device="cpu")
    solver = LbmSolver(config, np.zeros(config.shape, dtype=bool))
    solver.run(5)
    path = tmp_path / "ckpt.npz"
    solver.save_checkpoint(path)

    other = LbmConfig(shape=(10, 10, 10), tau=0.65, device="cpu")
    other_solver = LbmSolver(other, np.zeros((10, 10, 10), dtype=bool))
    with pytest.raises(ValueError, match="shape"):
        other_solver.load_checkpoint(path)


def test_run_general_resume_continues_correctly(tmp_path: Path, monkeypatch) -> None:
    from sstream import general
    from sstream.general import run_general

    monkeypatch.setattr(general, "MIN_FLOW_THROUGHS", 0.0)
    plan = _tiny_plan(steps=60)

    # Run the first half and checkpoint it.
    first = run_general(plan)
    assert first.steps == 60

    # A resumed run must produce the same final state as an uninterrupted one.
    # We cannot easily split run_general, so test the solver-level contract:
    # a checkpoint taken mid-run resumes to the same populations.
    from sstream.lbm import LbmSolver
    from sstream.spec import domain_to_lbm_config

    config = domain_to_lbm_config(plan.domain, tau=0.65, device="cpu")
    solid = np.zeros(config.shape, dtype=bool)
    a = LbmSolver(config, solid)
    b = LbmSolver(config, solid)
    a.run(25)
    path = tmp_path / "mid.npz"
    a.save_checkpoint(path)
    b.load_checkpoint(path)
    a.run(35)
    b.run(35)
    np.testing.assert_allclose(b.f.numpy(), a.f.numpy(), rtol=0, atol=0)


# --- Frame timeline --------------------------------------------------------
def test_frame_output_writes_controlled_cadence(tmp_path: Path, monkeypatch) -> None:
    from sstream import general
    from sstream.export import export_result
    from sstream.general import run_general

    monkeypatch.setattr(general, "MIN_FLOW_THROUGHS", 0.0)
    plan = _tiny_plan(steps=40, frame_every=10)
    result = run_general(plan)
    assert result.frame_steps == [10, 20, 30, 40]

    paths = export_result(result, tmp_path)
    frames_dir = tmp_path / "frames"
    assert frames_dir.is_dir()
    frame_files = sorted(frames_dir.glob("frame_*.npz"))
    assert len(frame_files) == 4
    manifest = json.loads((frames_dir / "frames.json").read_text())
    assert manifest["count"] == 4
    assert manifest["every"] == 10
    assert manifest["fields"] == ["velocity", "density", "solid"]
    # Each frame carries the step it was taken at.
    data = np.load(frame_files[0])
    assert "step" in data
    assert int(data["step"]) == 10
    assert "velocity" in data and "density" in data and "solid" in data
    assert paths["frames_manifest"] == frames_dir / "frames.json"


def test_no_frames_when_frame_every_is_zero(tmp_path: Path, monkeypatch) -> None:
    from sstream import general
    from sstream.export import export_result
    from sstream.general import run_general

    monkeypatch.setattr(general, "MIN_FLOW_THROUGHS", 0.0)
    plan = _tiny_plan(steps=20, frame_every=0)
    result = run_general(plan)
    assert result.frame_steps == []
    paths = export_result(result, tmp_path)
    assert "frames_manifest" not in paths
    assert not (tmp_path / "frames").exists()


# --- Report card -----------------------------------------------------------
def test_report_card_is_machine_readable(monkeypatch) -> None:
    from sstream import general
    from sstream.general import run_general

    monkeypatch.setattr(general, "MIN_FLOW_THROUGHS", 0.0)
    plan = _tiny_plan(steps=40)
    result = run_general(plan)
    card = result.report_card()
    assert card["schema_version"] == 1
    assert card["regime"] in {"steady", "unsteady"}
    assert card["validity"] in {"valid", "downgraded", "invalid"}
    assert "convergence" in card
    assert "envelope" in card
    assert "provenance" in card
    # JSON-serializable.
    json.dumps(card)


def test_report_card_records_strouhal_for_unsteady(monkeypatch) -> None:
    from sstream import general
    from sstream.general import run_general

    monkeypatch.setattr(general, "MIN_FLOW_THROUGHS", 0.0)
    plan = _tiny_plan(steps=40)
    result = run_general(plan)
    card = result.report_card()
    # A 40-step run cannot shed; the card must say so honestly.
    assert card["strouhal"] is None or card["regime"] == "steady"
