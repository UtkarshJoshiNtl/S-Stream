"""Stokes drag on a sphere vs Cd = 24/Re — fully periodic + body force.

Cleanest possible setup: a sphere at the centre of a fully periodic cubic
domain, driven by a uniform body force in +x.  No inlet/outlet walls, no
pressure-gradient BC — just periodic boundaries and a body force.  This
isolates the drag measurement from any inlet/outlet artefact.

The reference velocity is the mean fluid velocity (measured, not imposed).

Run from simulation/:
    python3 validation/stokes_sphere_bf.py [--d 16] [--n 64] [--steps 40000]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from sstream.lbm import LbmConfig, LbmSolver, pick_device
from sstream.lattice import CS2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=float, default=16.0, help="sphere diameter in cells")
    ap.add_argument("--n", type=int, default=64, help="cells per side (cubic domain)")
    ap.add_argument("--tau", type=float, default=1.8, help="relaxation time")
    ap.add_argument("--g", type=float, default=2e-6, help="body force per unit mass (x)")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    n, d, tau, g = args.n, args.d, args.tau, args.g
    r = d / 2.0
    nu = CS2 * (tau - 0.5)

    c = n / 2.0
    xs = np.arange(n)[:, None, None]
    ys = np.arange(n)[None, :, None]
    zs = np.arange(n)[None, None, :]
    solid = (xs - c) ** 2 + (ys - c) ** 2 + (zs - c) ** 2 <= r**2
    n_solid = int(solid.sum())

    print(f"grid          : {n}^3")
    print(f"sphere d      : {d} cells  (solid cells: {n_solid})")
    print(f"body force gx : {g}")
    print(f"tau           : {tau:.4f}  (nu={nu:.4f})")
    print(f"steps         : {args.steps}")
    print(f"device        : {device}")
    print(f"periodic      : x,y,z (fully periodic, body-force driven)")

    cfg = LbmConfig(
        shape=(n, n, n),
        tau=tau,
        smagorinsky=0.0,
        body_force=(g, 0.0, 0.0),
        periodic=(True, True, True),
        inlet_speed=0.0,
        device=device,
    )
    solver = LbmSolver(cfg, solid)
    solver.initialize()

    clock = time.perf_counter()
    drag_samples, u_samples = [], []
    for step in range(1, args.steps + 1):
        solver.step()
        if step > args.steps // 2 and step % 20 == 0:
            drag_samples.append(solver.total_wall_force()[0])
            u = solver.velocity()
            fluid = ~solid
            u_samples.append(float(u[:, :, :, 0][fluid].mean()))
    elapsed = time.perf_counter() - clock

    drag = float(np.mean(drag_samples)) if drag_samples else 0.0
    u_mean = float(np.mean(u_samples)) if u_samples else 0.0
    re_actual = u_mean * d / nu
    area = float(np.pi * r * r)
    dyn = 0.5 * u_mean * u_mean * area
    cd = drag / dyn if dyn > 0 else 0.0
    cd_ref = 24.0 / re_actual if re_actual > 0 else 0.0

    print("\n" + "=" * 70)
    print("Stokes sphere drag: Cd = 24/Re (exact, Re << 1)")
    print("=" * 70)
    print(f"{'U_mean (fluid)':>22} {u_mean:12.6f}")
    print(f"{'Re (actual)':>22} {re_actual:12.4f}")
    print(f"{'drag force (x)':>22} {drag:12.4f}")
    print(f"{'projected area':>22} {area:12.2f}")
    print(f"{'Cd (measured)':>22} {cd:12.4f}")
    print(f"{'Cd (24/Re)':>22} {cd_ref:12.4f}")
    print(f"{'rel error':>22} {abs(cd - cd_ref) / cd_ref if cd_ref else 0:11.2%}")
    print(f"{'elapsed':>22} {elapsed:11.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
