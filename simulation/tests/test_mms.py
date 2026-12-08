"""Method of manufactured solutions (MMS): verify the spatial order of accuracy.

We manufacture a smooth, divergence-free, periodic velocity field from a
stream function

    psi = A sin(k x) sin(k y),      u = dpsi/dy,  v = -dpsi/dx,

so ``u = A k sin(kx) cos(ky)`` and ``v = -A k cos(kx) sin(ky)``.  Because it is
a single Fourier mode, ``lap(u) = -2 k**2 u`` analytically and the convective
term is available in closed form.  Choosing the body force

    F = (u . grad) u - nu lap(u)

makes ``u`` an *exact* steady solution of the incompressible Navier-Stokes
equations with constant pressure (the force balances convection and viscosity
pointwise).

Refinement must keep the *physical* wavelength fixed: in lattice units that
means ``k = 2*pi/N``, so the same one-wave field is represented by more cells
as N grows.  The LBM error against the analytic field should then fall at the
documented second order.  The comparison uses the Guo physical velocity,
``u + F / (2 rho)``, not the raw population moment.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from sstream.convergence import observed_order
from sstream.lattice import CS2, DIRECTIONS, WEIGHTS
from sstream.lbm import LbmConfig, LbmSolver, pick_device

DEVICE = pick_device()

_DIRS = DIRECTIONS.astype(np.float64)
_WEIGHTS = WEIGHTS.astype(np.float64)

_U = 0.02  # peak manufactured speed, low Mach
_TAU = 0.7
_STEPS = 3000
_NZ = 4  # uniform in z; keeps the run small


def _equilibrium(rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    cu = np.tensordot(_DIRS, u, axes=([1], [3]))
    usq = (u * u).sum(axis=-1)
    return _WEIGHTS[:, None, None, None] * rho[None] * (
        1.0 + cu / CS2 + 0.5 * cu * cu / (CS2 * CS2) - 0.5 * usq[None] / CS2
    )


def _manufactured_fields(
    n: int, speed: float = _U, tau: float = _TAU
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic velocity and the body force that makes it a steady solution."""
    k = 2.0 * np.pi / n
    amplitude = speed / k
    nu = CS2 * (tau - 0.5)
    x = np.arange(n)[:, None, None] * 1.0
    y = np.arange(n)[None, :, None] * 1.0

    u = np.zeros((n, n, _NZ, 3), dtype=np.float64)
    u[..., 0] = amplitude * k * np.sin(k * x) * np.cos(k * y)
    u[..., 1] = -amplitude * k * np.cos(k * x) * np.sin(k * y)
    u = np.broadcast_to(u, (n, n, _NZ, 3)).copy()

    ux, uy = u[..., 0], u[..., 1]
    dux_dx = amplitude * k * k * np.cos(k * x) * np.cos(k * y)
    dux_dy = -amplitude * k * k * np.sin(k * x) * np.sin(k * y)
    duy_dx = amplitude * k * k * np.sin(k * x) * np.sin(k * y)
    duy_dy = -amplitude * k * k * np.cos(k * x) * np.cos(k * y)

    force = np.zeros_like(u)
    # F = (u . grad)u - nu lap(u), with lap(u) = -2 k^2 u for this mode.
    force[..., 0] = ux * dux_dx + uy * dux_dy + 2.0 * nu * k * k * ux
    force[..., 1] = ux * duy_dx + uy * duy_dy + 2.0 * nu * k * k * uy
    return u, force


def _l2_error(n: int) -> float:
    """Relative L2 velocity error of the steady LBM state at resolution ``n``."""
    analytic, force = _manufactured_fields(n)
    solver = LbmSolver(
        LbmConfig(
            shape=(n, n, _NZ),
            tau=_TAU,
            smagorinsky=0.0,
            periodic=(True, True, True),
            body_force_field=force,
            device=DEVICE,
        )
    )
    solver.f = wp.array(
        _equilibrium(np.ones((n, n, _NZ)), analytic).astype(np.float32),
        dtype=wp.float32,
        device=solver.device,
    )
    solver.run(_STEPS)

    # Guo convention: the physical velocity is the raw moment plus F/(2 rho).
    physical = solver.u.numpy() + force / (2.0 * solver.rho.numpy()[..., None])
    error = physical - analytic
    return float(np.sqrt((error * error).mean()) / _U)


def test_mms_recovers_second_order_spatial_accuracy() -> None:
    errors = [_l2_error(n) for n in (16, 32, 64)]
    # errors is coarse -> fine; observed_order wants fine -> medium -> coarse.
    order = observed_order(errors[::-1], refinement_ratio=2.0)
    assert 1.8 <= order <= 2.2, f"MMS observed order {order:.3f}, expected ~2"


def test_mms_error_decreases_with_refinement() -> None:
    errors = [_l2_error(n) for n in (16, 32, 64)]
    assert errors[0] > errors[1] > errors[2] > 0.0


def test_body_force_field_matches_the_uniform_scalar_force() -> None:
    """A constant force field must reproduce the scalar body-force path exactly."""
    shape = (8, 8, 4)
    g = (1.0e-4, -2.0e-4, 0.0)
    field = np.zeros(shape + (3,), dtype=np.float32)
    field[...] = g

    scalar = LbmSolver(
        LbmConfig(shape=shape, tau=0.7, periodic=(True, True, True), body_force=g, device=DEVICE)
    )
    varying = LbmSolver(
        LbmConfig(
            shape=shape,
            tau=0.7,
            periodic=(True, True, True),
            body_force_field=field,
            device=DEVICE,
        )
    )
    scalar.initialize(0.01)
    varying.initialize(0.01)
    scalar.step()
    varying.step()
    assert np.allclose(scalar.f.numpy(), varying.f.numpy(), atol=1e-7, rtol=1e-6)


def test_body_force_field_shape_is_validated() -> None:
    with pytest.raises(ValueError, match="body_force_field shape"):
        LbmConfig(shape=(8, 8, 8), body_force_field=np.zeros((8, 8, 3)))


def test_uniform_and_varying_force_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either body_force or body_force_field"):
        LbmConfig(
            shape=(8, 8, 4),
            body_force=(1.0e-4, 0.0, 0.0),
            body_force_field=np.zeros((8, 8, 4, 3)),
        )
