"""Stokes drag on a sphere vs the exact solution Cd = 24/Re.

Uniform flow past a sphere in the Stokes regime (Re << 1), where

    Cd = 24 / Re          (Stokes 1851)

Setup: sphere (procedural solid) in a channel, inlet velocity U on x0,
fixed-density outlet on x1, periodic y/z.  The periodic cross-section means
the sphere interacts with its periodic images (finite-domain confinement), so
``Cd = 24/Re`` is only an unconfined reference, not an exact matched-domain
prediction.  Drag is the x-component of the total force on the solid cells.

Run from simulation/:
    python3 validation/stokes_sphere.py [--d 16] [--nx 128] [--ny 96] [--nz 96]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from sstream.lbm import (
    BC_INLET,
    BC_OUTLET_FIXED_DENSITY,
    FaceBC,
    LbmConfig,
    LbmSolver,
    pick_device,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=float, default=16.0, help="sphere diameter in cells")
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=96)
    ap.add_argument("--nz", type=int, default=96)
    ap.add_argument("--re", type=float, default=0.5, help="target Reynolds number")
    ap.add_argument("--u", type=float, default=0.02, help="inlet speed (lattice)")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    nx, ny, nz = args.nx, args.ny, args.nz
    d, u_in, re_target = args.d, args.u, args.re
    r = d / 2.0

    nu_lattice = u_in * d / re_target
    tau = 0.5 + nu_lattice / (1.0 / 3.0)

    cx = 0.4 * nx
    cy, cz = ny / 2.0, nz / 2.0
    xs = np.arange(nx)[:, None, None]
    ys = np.arange(ny)[None, :, None]
    zs = np.arange(nz)[None, None, :]
    solid = (xs - cx) ** 2 + (ys - cy) ** 2 + (zs - cz) ** 2 <= r**2
    n_solid = int(solid.sum())

    print(f"grid          : {nx} x {ny} x {nz}")
    print(f"sphere d      : {d} cells  (solid cells: {n_solid})")
    print(f"inlet speed   : {u_in}")
    print(f"Re            : {re_target}")
    print(f"nu_lattice    : {nu_lattice:.5f}")
    print(f"tau           : {tau:.5f}")
    print(f"steps         : {args.steps}")
    print(f"device        : {device}")
    print(f"periodic      : y,z (periodic-image confinement, not an unconfined domain)")

    cfg = LbmConfig(
        shape=(nx, ny, nz),
        tau=tau,
        smagorinsky=0.0,
        inlet_speed=u_in,
        periodic=(False, True, True),
        boundaries={
            "x0": FaceBC(BC_INLET, (u_in, 0.0, 0.0)),
            "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
        },
        device=device,
    )
    solver = LbmSolver(cfg, solid)
    solver.initialize()

    clock = time.perf_counter()
    drag_samples = []
    for step in range(1, args.steps + 1):
        solver.step()
        if step > args.steps // 2 and step % 20 == 0:
            drag_samples.append(solver.total_wall_force()[0])
    elapsed = time.perf_counter() - clock

    drag = float(np.mean(drag_samples)) if drag_samples else 0.0
    area = float(np.pi * r * r)
    dyn = 0.5 * u_in * u_in * area
    cd = drag / dyn if dyn > 0 else 0.0
    cd_ref = 24.0 / re_target

    print("\n" + "=" * 70)
    print("Stokes sphere drag: Cd = 24/Re (exact, Re << 1)")
    print("=" * 70)
    print(f"{'quantity':>22} {'value':>12}")
    print("-" * 70)
    print(f"{'Re':>22} {re_target:12.4f}")
    print(f"{'drag force (x)':>22} {drag:12.4f}")
    print(f"{'projected area':>22} {area:12.2f}")
    print(f"{'Cd (measured)':>22} {cd:12.4f}")
    print(f"{'Cd (24/Re)':>22} {cd_ref:12.4f}")
    print(f"{'rel error':>22} {abs(cd - cd_ref) / cd_ref:11.2%}")
    print(f"{'elapsed':>22} {elapsed:11.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
