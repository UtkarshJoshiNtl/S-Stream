"""Taylor-Green vortex vs the exact decaying Navier-Stokes solution.

The Taylor-Green vortex is an exact solution of the 2-D incompressible
Navier-Stokes equations on a periodic domain.  The velocity field decays
exponentially due to viscosity while the nonlinear and pressure terms cancel
exactly.  This makes it the cleanest possible validation of the LBM's
Navier-Stokes recovery, time integration, and periodic boundary conditions.

Exact solution (lattice units, domain [0,nx] x [0,ny], nx=ny for
incompressibility):

    u(x,y,t) = -cos(2*pi*x/nx) * sin(2*pi*y/ny) * A * exp(-nu*k^2*t)
    v(x,y,t) =  sin(2*pi*x/nx) * cos(2*pi*y/ny) * A * exp(-nu*k^2*t)
    w(x,y,t) =  0

where k^2 = (2*pi/nx)^2 + (2*pi/ny)^2 and nu = cs2*(tau-0.5) is the LBM
kinematic viscosity in lattice units.  t is the number of lattice steps.

Reference:
    Taylor, G. I. & Green, A. E. (1937). "Mechanism of the production of
    small eddies from large ones." Proceedings of the Royal Society of
    London A, 158(895), 499-521.

Run from simulation/:
    python3 validation/taylor_green.py [--n 64] [--steps 500] [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import warp as wp

from sstream.lbm import LbmConfig, LbmSolver, pick_device
from sstream.lattice import CS2


@wp.kernel
def _init_tg_kernel(
    f: wp.array4d(dtype=wp.float32),
    solid: wp.array3d(dtype=wp.uint8),
    dirs: wp.array1d(dtype=wp.vec3i),
    weights: wp.array1d(dtype=wp.float32),
    rho_field: wp.array3d(dtype=wp.float32),
    u_field: wp.array3d(dtype=wp.vec3),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    cs2: float,
):
    """Initialize populations to equilibrium with a spatially-varying velocity."""
    x, y, z = wp.tid()
    ux_val = ux[x, y, z]
    uy_val = uy[x, y, z]
    uz_val = uz[x, y, z]
    rho_field[x, y, z] = 1.0
    u_field[x, y, z] = wp.vec3(ux_val, uy_val, uz_val)
    if solid[x, y, z] != wp.uint8(0):
        u_field[x, y, z] = wp.vec3(0.0, 0.0, 0.0)
        for i in range(19):
            f[i, x, y, z] = 0.0
        return
    speed2 = ux_val * ux_val + uy_val * uy_val + uz_val * uz_val
    for i in range(19):
        c = dirs[i]
        cu = float(c[0]) * ux_val + float(c[1]) * uy_val + float(c[2]) * uz_val
        f[i, x, y, z] = weights[i] * (
            1.0 + cu / cs2 + 0.5 * cu * cu / (cs2 * cs2) - 0.5 * speed2 / cs2
        )


def tg_velocity(nx, ny, nz, amplitude, decay, t):
    """Exact Taylor-Green velocity field at lattice time t.

    Returns (ux, uy, uz) each shaped (nx, ny, nz).
    """
    x = np.arange(nx)[:, None, None].astype(np.float64)
    y = np.arange(ny)[None, :, None].astype(np.float64)
    # Cell-centre coordinates mapped to [0, 2*pi].
    px = 2.0 * np.pi * (x + 0.5) / nx
    py = 2.0 * np.pi * (y + 0.5) / ny
    factor = amplitude * np.exp(-decay * t)
    ux = -np.cos(px) * np.sin(py) * factor
    uy = np.sin(px) * np.cos(py) * factor
    uz = np.zeros((nx, ny, nz), dtype=np.float64)
    # Broadcast to full 3-D.
    ux = np.broadcast_to(ux, (nx, ny, nz)).copy()
    uy = np.broadcast_to(uy, (nx, ny, nz)).copy()
    return ux, uy, uz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64, help="cells in x and y (must be equal)")
    ap.add_argument("--nz", type=int, default=4, help="cells in z (periodic)")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--amplitude", type=float, default=0.02, help="initial velocity amplitude (lattice)")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    n, nz = args.n, args.nz
    nx = ny = n
    amplitude = args.amplitude
    tau = args.tau

    nu_lat = CS2 * (tau - 0.5)
    k2 = (2.0 * np.pi / nx) ** 2 + (2.0 * np.pi / ny) ** 2
    decay_rate = nu_lat * k2  # exp(-decay_rate * t)

    print(f"grid          : {nx} x {ny} x {nz}")
    print(f"amplitude     : {amplitude}")
    print(f"tau           : {tau}")
    print(f"nu_lattice    : {nu_lat:.6f}")
    print(f"k^2           : {k2:.6e}")
    print(f"decay rate    : {decay_rate:.6e} per step")
    print(f"steps         : {args.steps}")
    print(f"device        : {device}")
    print(f"periodic      : x,y,z")

    cfg = LbmConfig(
        shape=(nx, ny, nz),
        tau=tau,
        smagorinsky=0.0,
        periodic=(True, True, True),
        device=device,
    )
    solver = LbmSolver(cfg)

    # Override the uniform initialization with the Taylor-Green vortex.
    ux0, uy0, uz0 = tg_velocity(nx, ny, nz, amplitude, decay_rate, 0)
    ux_wp = wp.array(ux0.astype(np.float32), dtype=wp.float32, device=device)
    uy_wp = wp.array(uy0.astype(np.float32), dtype=wp.float32, device=device)
    uz_wp = wp.array(uz0.astype(np.float32), dtype=wp.float32, device=device)
    wp.launch(
        _init_tg_kernel,
        dim=solver.shape,
        inputs=[
            solver.f, solver.solid, solver._dirs, solver._weights,
            solver.rho, solver.u, ux_wp, uy_wp, uz_wp, CS2,
        ],
        device=device,
    )
    solver.steps = 0

    # Verify initial condition matches exact solution at t=0.
    u_init = solver.velocity()
    err_init = np.sqrt(
        np.sum((u_init[..., 0] - ux0) ** 2 + (u_init[..., 1] - uy0) ** 2)
        / np.sum(ux0 ** 2 + uy0 ** 2)
    )
    print(f"\ninitial L2 error : {err_init:.3e}")

    # Run the simulation.
    clock = time.perf_counter()
    for step in range(1, args.steps + 1):
        solver.step()
        if step % (args.steps // 10) == 0:
            print(f"  step {step}/{args.steps}")
    elapsed = time.perf_counter() - clock

    # Compare final state to exact solution at t = steps.
    u_final = solver.velocity()
    ux_ex, uy_ex, uz_ex = tg_velocity(nx, ny, nz, amplitude, decay_rate, args.steps)

    # L2 error norm (relative).
    num = np.sum((u_final[..., 0] - ux_ex) ** 2 + (u_final[..., 1] - uy_ex) ** 2)
    den = np.sum(ux_ex ** 2 + uy_ex ** 2)
    l2_error = np.sqrt(num / den)

    # Max absolute error.
    max_err = max(
        np.abs(u_final[..., 0] - ux_ex).max(),
        np.abs(u_final[..., 1] - uy_ex).max(),
    )

    # Kinetic energy decay check.
    ke_sim = 0.5 * np.sum(u_final[..., 0] ** 2 + u_final[..., 1] ** 2)
    ke_ex = 0.5 * np.sum(ux_ex ** 2 + uy_ex ** 2)
    ke_ratio = ke_sim / ke_ex if ke_ex > 0 else 0.0

    print("\n" + "=" * 70)
    print("Taylor-Green vortex: LBM vs exact Navier-Stokes solution")
    print("=" * 70)
    print(f"{'quantity':>30} {'value':>14}")
    print("-" * 70)
    print(f"{'L2 relative error':>30} {l2_error:14.3e}")
    print(f"{'max abs error':>30} {max_err:14.3e}")
    print(f"{'KE ratio (sim/exact)':>30} {ke_ratio:14.6f}")
    print(f"{'elapsed':>30} {elapsed:13.1f}s")
    print("=" * 70)
    print(f"Reference: Taylor & Green (1937), Proc. R. Soc. Lond. A 158, 499-521")
    print(f"Expected L2 error < 1% for well-resolved low-Mach simulation.")


if __name__ == "__main__":
    main()
