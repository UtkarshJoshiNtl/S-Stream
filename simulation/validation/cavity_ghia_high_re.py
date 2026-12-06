"""Lid-driven cavity vs Ghia, Ghia & Shin (1982), Re = 400 and Re = 1000.

Extends the Re=100 benchmark (``cavity_ghia.py``) to higher Reynolds numbers.
At Re=400 and Re=1000 the flow develops secondary vortices and the primary
vortex strengthens, providing a more stringent test of the solver's ability
to capture complex flow structures.

The u-velocity along the vertical centreline (x=0.5) is compared to Tables
II and III of:

    Ghia, U. K. N. G., Ghia, K. N., & Shin, C. T. (1982).
    "High-Re solutions for incompressible flow using the
    Navier-Stokes equations and a multigrid method."
    Journal of Computational Physics, 48(3), 387-411.

At Re=400 and Re=1000, the LBM may need the Smagorinsky LES model for
stability.  This script uses the standard BGK collision (no Smagorinsky)
and reports whether the solution remains stable.

Run from simulation/:
    python3 validation/cavity_ghia_high_re.py --re 400 [--n 128] [--steps 100000]
    python3 validation/cavity_ghia_high_re.py --re 1000 [--n 128] [--steps 150000]
"""

from __future__ import annotations

import argparse
import sys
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

# Ghia et al. (1982) Table I: u-velocity along vertical centreline x=0.5,
# normalised by lid speed.  y measured from bottom wall (0) to lid (1).
# The table contains all Reynolds numbers in columns; we extract Re=400
# and Re=1000.
GHIA_Y = np.array([
    1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172,
    0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000,
])
GHIA_U_RE400 = np.array([
    1.00000, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135,
    -0.11477, -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266,
    -0.08186, 0.00000,
])
GHIA_U_RE1000 = np.array([
    1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702,
    -0.06080, -0.10648, -0.27805, -0.38289, -0.29730, -0.22220, -0.20196,
    -0.18109, 0.00000,
])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=400.0, choices=[400.0, 1000.0])
    ap.add_argument("--n", type=int, default=128, help="cells along each cavity side")
    ap.add_argument("--nz", type=int, default=4, help="cells across the thin depth")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--u", type=float, default=0.05, help="lid speed (lattice units)")
    ap.add_argument("--smagorinsky", type=float, default=0.0,
                    help="Smagorinsky constant (0 = no LES model)")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    n, nz, u_lid = args.n, args.nz, args.u
    re = args.re

    # Re = U * L / nu  ->  nu_lattice = U * n / Re  (L = n cells)
    nu_lattice = u_lid * n / re
    tau = 0.5 + nu_lattice / CS2

    print(f"grid          : {n} x {n} x {nz}")
    print(f"lid speed     : {u_lid}")
    print(f"Re            : {re}")
    print(f"nu_lattice    : {nu_lattice:.5f}")
    print(f"tau           : {tau:.5f}")
    print(f"smagorinsky   : {args.smagorinsky}")
    print(f"steps         : {args.steps}")
    print(f"device        : {device}")

    if tau < 0.51:
        print(f"WARNING: tau={tau:.4f} is very close to 0.5 (stability limit).")
        print(f"Consider using --smagorinsky 0.1 or higher resolution.")

    cfg = LbmConfig(
        shape=(n, n, nz),
        tau=tau,
        smagorinsky=args.smagorinsky,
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

    # Check for NaN during the run.
    nan_detected = False
    for step in range(1, args.steps + 1):
        solver.step()
        if step % (args.steps // 10) == 0:
            u_check = solver.velocity()
            if np.isnan(u_check).any():
                print(f"  step {step}/{args.steps} — NaN DETECTED, stopping")
                nan_detected = True
                break
            print(f"  step {step}/{args.steps}")

    if nan_detected:
        print("\nSimulation became unstable (NaN). Try higher resolution or Smagorinsky.")
        return

    u = solver.velocity()
    x_c = n // 2
    z_c = nz // 2
    u_x = u[x_c, :, z_c, 0] / u_lid

    y_cells = (np.arange(n) + 0.5) / n
    u_interp = np.interp(GHIA_Y, y_cells, u_x)

    # Select reference data.
    if re == 400.0:
        ref = GHIA_U_RE400
    else:
        ref = GHIA_U_RE1000

    print("\n" + "=" * 78)
    print(f"u-velocity along vertical centreline (x=0.5), Re={re:.0f}")
    print(f"Ghia et al. (1982) Table I, Re={re:.0f} column")
    print("=" * 78)
    print(f"{'y':>8} {'LBM':>10} {'Ghia':>10} {'abs err':>10}")
    print("-" * 78)
    max_err = 0.0
    for y, ours, ref_val in zip(GHIA_Y, u_interp, ref):
        err = abs(ours - ref_val)
        max_err = max(max_err, err)
        print(f"{y:8.4f} {ours:10.5f} {ref_val:10.5f} {err:10.5f}")
    print("-" * 78)
    print(f"max abs error : {max_err:.5f}")
    print(f"mean abs error: {np.mean(np.abs(u_interp - ref)):.5f}")
    print("=" * 78)

    # Also check the horizontal centreline (v-velocity) for completeness.
    # Ghia Table II also has v-velocity along horizontal centreline.
    # We skip this for brevity but note it as a future extension.


if __name__ == "__main__":
    main()
