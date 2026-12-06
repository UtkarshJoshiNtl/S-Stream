"""Plane Couette flow vs the exact linear velocity profile.

Plane Couette flow: two infinite parallel plates, the top moving at speed U
in the x-direction, the bottom stationary.  The exact steady-state solution
of the Navier-Stokes equations is a linear velocity profile:

    u(y) = U * (y - y_bottom) / (y_top - y_bottom)
    v = w = 0

This validates the moving-wall boundary condition and the shear-flow
recovery of the LBM.  The flow is periodic in x and z; walls are in y.

Reference: classical (e.g. White, Viscous Fluid Flow, 3rd ed., Section 3-2).

Run from simulation/:
    python3 validation/couette.py [--ny 32] [--steps 20000] [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from sstream.lbm import (
    BC_WALL_MOVING,
    BC_WALL_NOSLIP,
    FaceBC,
    LbmConfig,
    LbmSolver,
    pick_device,
)
from sstream.lattice import CS2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=8, help="cells in x (periodic)")
    ap.add_argument("--ny", type=int, default=32, help="cells in y (wall-normal)")
    ap.add_argument("--nz", type=int, default=4, help="cells in z (periodic)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--u", type=float, default=0.05, help="top wall speed (lattice)")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    nx, ny, nz = args.nx, args.ny, args.nz
    u_wall = args.u
    tau = args.tau

    nu_lat = CS2 * (tau - 0.5)

    print(f"grid          : {nx} x {ny} x {nz}")
    print(f"wall speed    : {u_wall}")
    print(f"tau           : {tau}")
    print(f"nu_lattice    : {nu_lat:.6f}")
    print(f"steps         : {args.steps}")
    print(f"device        : {device}")
    print(f"periodic      : x,z")
    print(f"walls         : y (bottom no-slip, top moving)")

    cfg = LbmConfig(
        shape=(nx, ny, nz),
        tau=tau,
        smagorinsky=0.0,
        periodic=(True, False, True),
        boundaries={
            "y0": FaceBC(BC_WALL_NOSLIP),
            "y1": FaceBC(BC_WALL_MOVING, (u_wall, 0.0, 0.0)),
        },
        device=device,
    )
    solver = LbmSolver(cfg)
    solver.initialize()

    clock = time.perf_counter()
    for step in range(1, args.steps + 1):
        solver.step()
        if step % (args.steps // 10) == 0:
            print(f"  step {step}/{args.steps}")
    elapsed = time.perf_counter() - clock

    # Extract u-velocity along the wall-normal centreline.
    u = solver.velocity()  # (nx, ny, nz, 3)
    x_c = nx // 2
    z_c = nz // 2
    u_x = u[x_c, :, z_c, 0]  # (ny,)

    # Exact solution: linear from 0 at bottom wall to u_wall at top wall.
    # With half-way bounce-back, walls are at y=-0.5 and y=ny-0.5.
    # Cell centres are at y=0,1,...,ny-1.  The exact profile at cell centre j:
    #   u_exact(j) = u_wall * (j + 0.5) / ny
    # (linear interpolation between wall positions -0.5 and ny-0.5).
    y_cells = np.arange(ny)
    u_exact = u_wall * (y_cells + 0.5) / ny

    # Only compare fluid cells (exclude any solid, though there are none here).
    # All cells are fluid in Couette flow.
    error = np.abs(u_x - u_exact)
    max_err = error.max()
    mean_err = error.mean()
    rel_err = max_err / u_wall

    # Also check v and w are zero.
    v_max = np.abs(u[x_c, :, z_c, 1]).max()
    w_max = np.abs(u[x_c, :, z_c, 2]).max()

    print("\n" + "=" * 70)
    print("Plane Couette flow: LBM vs exact linear profile")
    print("=" * 70)
    print(f"{'quantity':>30} {'value':>14}")
    print("-" * 70)
    print(f"{'max abs error (u)':>30} {max_err:14.3e}")
    print(f"{'mean abs error (u)':>30} {mean_err:14.3e}")
    print(f"{'relative error':>30} {rel_err:14.3e}")
    print(f"{'max |v|':>30} {v_max:14.3e}")
    print(f"{'max |w|':>30} {w_max:14.3e}")
    print(f"{'elapsed':>30} {elapsed:13.1f}s")
    print("=" * 70)
    print(f"Reference: White, Viscous Fluid Flow, 3rd ed., Section 3-2")
    print(f"Expected relative error < 1% for steady Couette flow.")

    # Print the profile for inspection.
    print("\n  y    LBM u      exact u     error")
    print("  " + "-" * 40)
    for j in range(0, ny, max(1, ny // 8)):
        print(f"  {j:3d}  {u_x[j]:.6f}  {u_exact[j]:.6f}  {error[j]:.2e}")


if __name__ == "__main__":
    main()
