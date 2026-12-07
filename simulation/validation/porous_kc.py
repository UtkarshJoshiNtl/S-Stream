"""Permeability of a random sphere porous medium vs Kozeny-Carman.

Darcy's law for flow through a porous medium:

    U = -(k / mu) * dp/dx        =>        k = U * mu * L / dp

with mu = nu (rho=1) in lattice units, U the mean fluid velocity, L the
length between pressure-measurement planes, and dp = cs2*(rho_in-rho_out)
the pressure drop (LBM pressure p = cs2*rho has units of velocity^2).

The Kozeny-Carman correlation for a packed bed of spheres:

    k = d_p^2 * phi^3 / (180 * (1-phi)^2)

where d_p is the particle diameter and phi the porosity (fluid fraction).

Setup: random spheres (radius r cells) as obstacles in a channel, inlet on
x0, fixed-density outlet on x1, periodic y/z.  Porosity is set by thinning.

Run from simulation/:
    python3 validation/porous_kc.py [--r 4] [--porosity 0.7] [--steps 40000]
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
from sstream.lattice import CS2


def build_porous(nx, ny, nz, r, porosity, seed):
    """Random spheres thinned to the target porosity (fluid fraction).

    Spheres span the full y/z cross-section and are wrapped periodically in
    y/z (matching the solver's periodic y/z boundaries), so there are no
    clear bypass channels.  In x they stay interior (>= r+2 from inlet/outlet)
    so the inlet/outlet faces remain clean.
    """
    rng = np.random.default_rng(seed)
    solid = np.zeros((nx, ny, nz), dtype=bool)
    # Place enough spheres to exceed the target solid fraction, then thin.
    n_obstacles = int((1.0 - porosity) * nx * ny * nz / (4.0 / 3.0 * np.pi * r**3) * 1.5)
    margin = int(r) + 2
    for _ in range(n_obstacles):
        cx = rng.uniform(margin, nx - margin)
        cy = rng.uniform(0.0, ny)
        cz = rng.uniform(0.0, nz)
        x0, x1 = max(0, int(cx - r)), min(nx, int(cx + r) + 1)
        if x1 <= x0:
            continue
        # Wrap the sphere periodically in y/z by adding its 3x3 images.
        for dy in (-ny, 0, ny):
            for dz in (-nz, 0, nz):
                cyy, czz = cy + dy, cz + dz
                y0, y1 = max(0, int(cyy - r)), min(ny, int(cyy + r) + 1)
                z0, z1 = max(0, int(czz - r)), min(nz, int(czz + r) + 1)
                if y1 <= y0 or z1 <= z0:
                    continue
                xs = np.arange(x0, x1)[:, None, None]
                ys = np.arange(y0, y1)[None, :, None]
                zs = np.arange(z0, z1)[None, None, :]
                sub = (xs - cx) ** 2 + (ys - cyy) ** 2 + (zs - czz) ** 2 <= r**2
                solid[x0:x1, y0:y1, z0:z1] |= sub
    # Thin to target solid fraction = 1 - porosity.
    target_solid = int((1.0 - porosity) * solid.size)
    current = int(solid.sum())
    if current > target_solid:
        flat = np.flatnonzero(solid.ravel())
        to_clear = rng.choice(flat, size=current - target_solid, replace=False)
        solid.ravel()[to_clear] = False
    return solid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=96)
    ap.add_argument("--ny", type=int, default=48)
    ap.add_argument("--nz", type=int, default=48)
    ap.add_argument("--r", type=float, default=4.0, help="obstacle radius in cells")
    ap.add_argument("--porosity", type=float, default=0.7, help="fluid fraction")
    ap.add_argument("--u", type=float, default=0.01, help="inlet speed (lattice)")
    ap.add_argument("--re", type=float, default=1.0, help="target Re based on d_p")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    nx, ny, nz = args.nx, args.ny, args.nz
    r, porosity, u_in = args.r, args.porosity, args.u
    d_p = 2.0 * r

    # Viscosity from Re = U*d_p/nu.
    nu = u_in * d_p / args.re
    tau = 0.5 + nu / CS2

    solid = build_porous(nx, ny, nz, r, porosity, args.seed)
    n_solid = int(solid.sum())
    actual_porosity = 1.0 - n_solid / solid.size

    print(f"grid          : {nx} x {ny} x {nz}")
    print(f"obstacle r    : {r} cells (d_p={d_p})")
    print(f"porosity      : target {porosity}, actual {actual_porosity:.4f}")
    print(f"solid cells   : {n_solid}")
    print(f"inlet speed   : {u_in}")
    print(f"Re (d_p)      : {args.re}")
    print(f"nu_lattice    : {nu:.5f}  tau={tau:.5f}")
    print(f"steps         : {args.steps}")
    print(f"device        : {device}")
    print(f"periodic      : y,z")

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
    for step in range(1, args.steps + 1):
        solver.step()
    elapsed = time.perf_counter() - clock

    # Measure pressure (rho) and velocity in the fully-developed interior.
    rho = solver.density()
    vel = solver.velocity()
    x_in = nx // 4
    x_out = 3 * nx // 4
    L = x_out - x_in

    # Mean density over the cross-section at each plane (fluid cells only).
    fluid = ~solid
    rho_in = float(rho[x_in][fluid[x_in]].mean())
    rho_out = float(rho[x_out][fluid[x_out]].mean())
    # Darcy's law uses the superficial velocity: volumetric flux divided by the
    # whole cross-section area (including solids), not the pore-averaged speed.
    slab = np.zeros((nx, ny, nz), dtype=bool)
    slab[x_in : x_out + 1] = True
    u_superficial = float(vel[:, :, :, 0][slab].mean())
    u_pore = float(vel[:, :, :, 0][fluid & slab].mean())

    dp = CS2 * (rho_in - rho_out)  # pressure drop (units of velocity^2)
    k_sim = u_superficial * nu * L / dp if dp > 0 else 0.0

    # Kozeny-Carman in lattice units (cells^2).
    k_kc = d_p**2 * actual_porosity**3 / (180.0 * (1.0 - actual_porosity) ** 2)

    print("\n" + "=" * 70)
    print("Porous medium permeability: Darcy vs Kozeny-Carman")
    print("=" * 70)
    print(f"{'quantity':>24} {'value':>14}")
    print("-" * 70)
    print(f"{'rho_in':>24} {rho_in:14.6f}")
    print(f"{'rho_out':>24} {rho_out:14.6f}")
    print(f"{'pressure drop dp':>24} {dp:14.6e}")
    print(f"{'U_superficial (Darcy)':>24} {u_superficial:14.6f}")
    print(f"{'U_pore (fluid mean)':>24} {u_pore:14.6f}")
    print(f"{'L (cells)':>24} {L:14d}")
    print(f"{'k (simulation)':>24} {k_sim:14.6f}")
    print(f"{'k (Kozeny-Carman)':>24} {k_kc:14.6f}")
    print(f"{'ratio sim/KC':>24} {k_sim / k_kc if k_kc else 0:14.3f}")
    print(f"{'elapsed':>24} {elapsed:13.1f}s")
    print("=" * 70)
    print("Note: Kozeny-Carman is for packed beds of uniform spheres; the")
    print("random thinned-sphere medium is only order-of-magnitude comparable.")
    print("k uses the superficial (Darcy) velocity U_superficial = Q/A_total.")


if __name__ == "__main__":
    main()
