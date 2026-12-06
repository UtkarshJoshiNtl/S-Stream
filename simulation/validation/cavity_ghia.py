"""Lid-driven cavity vs Ghia, Ghia & Shin (1982), Re = 100.

Reproduces the classic benchmark: a square cavity with the top lid moving
in +x at uniform speed, all other walls stationary no-slip.  The u-velocity
along the vertical centreline (x = 0.5) is compared to Table I of

    Ghia, U. K. N. G., Ghia, K. N., & Shin, C. T. (1982).
    "High-Re solutions for incomcompressible flow using the
    Navier-Stokes equations and a multigrid method."
    Journal of Computational Physics, 48(3), 387-411.

The cavity is 2-D (thin z-depth, periodic in z) so the comparison is
meaningful.  Velocities are normalised by the lid speed.

Run from simulation/:
    python3 validation/cavity_ghia.py [--n 128] [--steps 80000] [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running this script directly from simulation/ without installing.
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

# Ghia et al. (1982) Table I, Re = 100: u-velocity along the vertical
# centreline x = 0.5, normalised by the lid speed.  y is measured from the
# bottom wall (0) to the lid (1).
GHIA_Y = np.array([
    1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172,
    0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000,
])
GHIA_U_RE100 = np.array([
    1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641,
    -0.20581, -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192,
    -0.03717, 0.00000,
])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128, help="cells along each cavity side")
    ap.add_argument("--nz", type=int, default=4, help="cells across the thin depth")
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--u", type=float, default=0.05, help="lid speed (lattice units)")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    n, nz, u_lid = args.n, args.nz, args.u

    # Re = U * L / nu  ->  nu_lattice = U * n / Re  (L = n cells)
    nu_lattice = u_lid * n / args.re
    tau = 0.5 + nu_lattice / CS2

    print(f"grid          : {n} x {n} x {nz}")
    print(f"lid speed     : {u_lid}")
    print(f"Re            : {args.re}")
    print(f"nu_lattice    : {nu_lattice:.5f}")
    print(f"tau           : {tau:.5f}")
    print(f"steps         : {args.steps}")
    print(f"device        : {device}")

    # Boundaries: lid on ymax moving +x; bottom ymin no-slip; sides xmin/xmax
    # no-slip; z periodic (thin 2-D depth).
    cfg = LbmConfig(
        shape=(n, n, nz),
        tau=tau,
        smagorinsky=0.0,
        periodic=(False, False, True),
        boundaries={
            "y1": FaceBC(BC_WALL_MOVING, (u_lid, 0.0, 0.0)),
            "y0": FaceBC(BC_WALL_NOSLIP),
            "x0": FaceBC(BC_WALL_NOSLIP),
            "x1": FaceBC(BC_WALL_NOSLIP),
        },
        device=device,
    )
    solver = LbmSolver(cfg)
    solver.initialize()

    for step in range(1, args.steps + 1):
        solver.step()
        if step % (args.steps // 10) == 0:
            print(f"  step {step}/{args.steps}")

    u = solver.velocity()  # (nx, ny, nz, 3)
    # Vertical centreline: x = n/2, z = nz/2, varying y.
    x_c = n // 2
    z_c = nz // 2
    u_x = u[x_c, :, z_c, 0] / u_lid  # normalise by lid speed

    # Map cell index j (0..n-1) to Ghia y in [0,1]: cell centre at (j+0.5)/n.
    y_cells = (np.arange(n) + 0.5) / n
    # Interpolate our profile onto Ghia's y points.
    u_interp = np.interp(GHIA_Y, y_cells, u_x)

    print("\n" + "=" * 78)
    print("u-velocity along vertical centreline (x=0.5), normalised by lid speed")
    print("=" * 78)
    print(f"{'y':>8} {'LBM':>10} {'Ghia Re=100':>12} {'abs err':>10}")
    print("-" * 78)
    max_err = 0.0
    for y, ours, ref in zip(GHIA_Y, u_interp, GHIA_U_RE100):
        err = abs(ours - ref)
        max_err = max(max_err, err)
        print(f"{y:8.4f} {ours:10.5f} {ref:12.5f} {err:10.5f}")
    print("-" * 78)
    print(f"max abs error : {max_err:.5f}")
    print(f"mean abs error: {np.mean(np.abs(u_interp - GHIA_U_RE100)):.5f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
