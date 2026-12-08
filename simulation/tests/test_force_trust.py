"""Independent force trust and conservation checks for the LBM core.

These tests deliberately do not reuse the solver's own bookkeeping.  A drag or
lift number is only trustworthy if it can be reproduced by a route that does
not share the momentum-exchange derivation, so:

* **Control-volume balance** — in a periodic body-forced domain at steady
  state, the total force the walls exert on the fluid must equal the momentum
  injected by the body force, ``g * N_fluid``.  This is Newton's law for the
  control volume and is independent of the per-link bounce-back accounting.
* **Deterministic reduction** — ``total_wall_force_exact`` sums the per-cell
  force on the host in a fixed order, so repeated calls are bit-identical and
  agree with the GPU atomic reduction.
* **Mass/momentum conservation** — collision and periodic streaming conserve
  both; we rebuild the moments from the raw populations so the check cannot be
  fooled by a stale macro field.
* **Cross-device differential** — the CPU and CUDA kernels must produce the
  same state after one step and after a short run.
* **NumPy reference step** — a standalone BGK streaming+collision step must
  match the Warp kernel, which pins the lattice ordering, the weights, and the
  sign/factor conventions.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from sstream.lattice import CS2, DIRECTIONS, WEIGHTS
from sstream.lbm import LbmConfig, LbmSolver, pick_device

DEVICE = pick_device()

# float64 copies of the lattice tables for the independent NumPy reference.
_DIRS = DIRECTIONS.astype(np.float64)
_WEIGHTS = WEIGHTS.astype(np.float64)


# --- geometry helpers ------------------------------------------------------
def _sphere_mask(shape: tuple[int, int, int], radius: float) -> np.ndarray:
    nx, ny, nz = shape
    xs = np.arange(nx)[:, None, None]
    ys = np.arange(ny)[None, :, None]
    zs = np.arange(nz)[None, None, :]
    return (xs - nx / 2.0) ** 2 + (ys - ny / 2.0) ** 2 + (zs - nz / 2.0) ** 2 <= radius**2


def _cylinder_mask(shape: tuple[int, int, int], radius: float) -> np.ndarray:
    nx, ny, nz = shape
    xs = np.arange(nx)[:, None, None]
    ys = np.arange(ny)[None, :, None]
    section = (xs - nx / 2.0) ** 2 + (ys - ny / 2.0) ** 2 <= radius**2
    return np.broadcast_to(section, (nx, ny, nz)).copy()


# --- independent NumPy reference ------------------------------------------
def _equilibrium(rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    """D3Q19 equilibrium populations, shape ``(19, nx, ny, nz)``."""
    cu = np.tensordot(_DIRS, u, axes=([1], [3]))
    usq = (u * u).sum(axis=-1)
    return _WEIGHTS[:, None, None, None] * rho[None] * (
        1.0
        + cu / CS2
        + 0.5 * cu * cu / (CS2 * CS2)
        - 0.5 * usq[None] / CS2
    )


def _perturbed_state(shape: tuple[int, int, int]) -> np.ndarray:
    """A smooth, non-uniform, low-Mach state (deterministic, no RNG)."""
    nx, ny, nz = shape
    x = np.arange(nx)[:, None, None]
    y = np.arange(ny)[None, :, None]
    z = np.arange(nz)[None, None, :]
    rho = 1.0 + 0.02 * np.sin(2.0 * np.pi * x / nx) * np.cos(2.0 * np.pi * y / ny)
    u = np.empty(shape + (3,), dtype=np.float64)
    u[..., 0] = 0.01 + 0.03 * np.sin(2.0 * np.pi * y / ny)
    u[..., 1] = 0.02 * np.cos(2.0 * np.pi * z / nz)
    u[..., 2] = 0.01 * np.sin(2.0 * np.pi * x / nx)
    return _equilibrium(rho, u)


def _raw_moments(f: np.ndarray) -> tuple[float, np.ndarray]:
    """Total mass and momentum rebuilt from raw populations ``(19,nx,ny,nz)``."""
    rho = f.sum(axis=0)
    momentum_density = np.tensordot(_DIRS, f, axes=([0], [0]))
    return float(rho.sum()), momentum_density.sum(axis=(1, 2, 3))


def _numpy_stream(f: np.ndarray) -> np.ndarray:
    """Periodic pull-streaming: ``out[i,x,y,z] = f[i, x-c_i]``."""
    out = np.empty_like(f)
    for i, (cx, cy, cz) in enumerate(DIRECTIONS):
        shifted = np.roll(f[i], int(cx), axis=0)
        shifted = np.roll(shifted, int(cy), axis=1)
        out[i] = np.roll(shifted, int(cz), axis=2)
    return out


def _numpy_bgk_step(f: np.ndarray, tau: float) -> np.ndarray:
    """One periodic, force-free BGK step, independent of the Warp kernel."""
    streamed = _numpy_stream(f)
    rho = streamed.sum(axis=0)
    u = np.tensordot(_DIRS, streamed, axes=([0], [0])) / rho
    u = u.transpose(1, 2, 3, 0)
    feq = _equilibrium(rho, u)
    return streamed - (streamed - feq) / tau


# --- control-volume force balance -----------------------------------------
@pytest.mark.parametrize(
    ("name", "shape", "mask_fn"),
    [
        ("sphere", (20, 20, 20), _sphere_mask),
        ("cylinder", (20, 20, 4), _cylinder_mask),
    ],
)
def test_wall_force_balances_injected_body_force(
    name: str, shape: tuple[int, int, int], mask_fn
) -> None:
    """Steady periodic forcing: wall force == ``g * N_fluid`` to 2%."""
    g = 3.0e-5
    mask = mask_fn(shape, 2.5)
    fluid_cells = int((~mask).sum())
    solver = LbmSolver(
        LbmConfig(
            shape=shape,
            tau=0.7,
            periodic=(True, True, True),
            body_force=(g, 0.0, 0.0),
            device=DEVICE,
        ),
        mask,
    )
    solver.initialize()
    solver.run(8000)

    measured = float(solver.total_wall_force_exact()[0])
    expected = g * fluid_cells
    assert measured == pytest.approx(expected, rel=0.02), (
        f"{name}: wall force {measured:.6e} does not balance injected "
        f"momentum {expected:.6e}"
    )


def test_force_reduction_is_deterministic_and_device_independent() -> None:
    """Repeated host reductions are bit-identical and match the atomic path."""
    shape = (16, 16, 16)
    mask = _sphere_mask(shape, 2.5)
    solver = LbmSolver(
        LbmConfig(shape=shape, tau=0.7, periodic=(True, True, True), device=DEVICE),
        mask,
    )
    solver.initialize(0.02)
    solver.run(500)

    first = solver.total_wall_force_exact()
    second = solver.total_wall_force_exact()
    assert np.array_equal(first, second), "host force reduction is not reproducible"

    atomic = solver.total_wall_force()
    assert atomic == pytest.approx(first, rel=1e-3, abs=1e-9)


# --- conservation ----------------------------------------------------------
def test_periodic_collision_conserves_mass_and_momentum() -> None:
    """A closed, unforced periodic domain conserves mass and momentum."""
    shape = (10, 8, 6)
    initial = _perturbed_state(shape).astype(np.float32)
    solver = LbmSolver(LbmConfig(shape=shape, tau=0.7, periodic=(True, True, True), device=DEVICE))
    # Install a genuinely non-uniform state; the constructor only fills a
    # uniform equilibrium.  Reading the moments back from ``f`` (not the
    # cached macro fields) keeps the check independent of solver bookkeeping.
    solver.f = wp.array(initial, dtype=wp.float32, device=solver.device)

    mass0, momentum0 = _raw_moments(solver.f.numpy().astype(np.float64))
    solver.run(200)
    mass1, momentum1 = _raw_moments(solver.f.numpy().astype(np.float64))

    assert mass1 == pytest.approx(mass0, rel=1e-4)
    # The transverse components are zero by symmetry and only pick up float32
    # rounding, so the absolute floor is set by round-off, not physics.
    assert np.allclose(momentum1, momentum0, rtol=1e-4, atol=1e-5)


# --- cross-device differential --------------------------------------------
def _channel_with_obstacle(device: str) -> LbmSolver:
    nx, ny, nz = 16, 12, 10
    mask = np.zeros((nx, ny, nz), dtype=bool)
    mask[:, 0, :] = True
    mask[:, -1, :] = True
    mask[nx // 2 - 1 : nx // 2 + 2, ny // 2 - 1 : ny // 2 + 2, nz // 2 - 1 : nz // 2 + 2] = True
    solver = LbmSolver(
        LbmConfig(shape=(nx, ny, nz), tau=0.7, periodic=(True, False, True), device=device),
        mask,
    )
    solver.initialize(0.03, 0.0, 0.0)
    return solver


@pytest.mark.skipif(DEVICE != "cuda", reason="needs a CUDA device to compare against the CPU kernel")
def test_cpu_and_gpu_agree_for_one_step_and_a_short_run() -> None:
    cpu = _channel_with_obstacle("cpu")
    gpu = _channel_with_obstacle(DEVICE)

    cpu.step()
    gpu.step()
    assert np.allclose(cpu.f.numpy(), gpu.f.numpy(), atol=1e-6, rtol=1e-5)

    cpu.run(49)
    gpu.run(49)
    assert np.allclose(cpu.f.numpy(), gpu.f.numpy(), atol=1e-6, rtol=1e-5), (
        "CPU and CUDA kernels diverge over a short run"
    )


# --- NumPy reference step --------------------------------------------------
def test_one_step_matches_a_numpy_bgk_reference() -> None:
    """The Warp kernel reproduces an independent NumPy streaming+BGK step."""
    shape = (10, 8, 6)
    tau = 0.7
    initial = _perturbed_state(shape).astype(np.float32)
    solver = LbmSolver(LbmConfig(shape=shape, tau=tau, periodic=(True, True, True), device=DEVICE))
    solver.f = wp.array(initial, dtype=wp.float32, device=solver.device)

    solver.step()
    got = solver.f.numpy().astype(np.float64)
    want = _numpy_bgk_step(initial.astype(np.float64), tau)

    assert np.allclose(got, want, atol=1e-6, rtol=1e-5), (
        f"max |kernel - numpy reference| = {np.abs(got - want).max():.3e}"
    )
