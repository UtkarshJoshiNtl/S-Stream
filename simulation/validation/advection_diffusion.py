"""Dye advection in uniform flow — validates the semi-Lagrangian scheme.

The :class:`sstream.dye.DyeField` advects a passive scalar using a
semi-Lagrangian step (trace backwards along the velocity, trilinear sample).
This test verifies that a Gaussian dye pulse translates with the correct
speed in a uniform flow, and that its peak amplitude is preserved (no
numerical diffusion beyond the scheme's inherent dissipation).

Setup: periodic domain, uniform velocity U in +x, no solid.  A Gaussian
pulse is initialised at the centre.  After N steps, the pulse centre of mass
should have moved by U*N cells in +x.

This is NOT a diffusion validation — the DyeField has no explicit diffusion
term.  Viscous diffusion of the velocity field is validated by the
Taylor-Green vortex test.

Reference: semi-Lagrangian advection (Staniforth & Cote, 1991, Mon. Wea.
Rev. 119, 2206-2223).

Run from simulation/:
    python3 validation/advection_diffusion.py [--nx 128] [--steps 200] [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import warp as wp

from sstream.dye import DyeField
from sstream.lbm import LbmConfig, LbmSolver, pick_device
from sstream.lattice import CS2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=16)
    ap.add_argument("--nz", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--u", type=float, default=0.05, help="uniform flow speed (lattice)")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    nx, ny, nz = args.nx, args.ny, args.nz
    u_flow = args.u
    tau = args.tau

    nu_lat = CS2 * (tau - 0.5)

    print(f"grid          : {nx} x {ny} x {nz}")
    print(f"flow speed    : {u_flow}")
    print(f"tau           : {tau}")
    print(f"nu_lattice    : {nu_lat:.6f}")
    print(f"steps         : {args.steps}")
    print(f"device        : {device}")
    print(f"periodic      : x,y,z")

    # Uniform flow: periodic in all directions, initialise with uniform velocity.
    # No body force needed — periodic domain preserves uniform flow exactly.
    cfg = LbmConfig(
        shape=(nx, ny, nz),
        tau=tau,
        smagorinsky=0.0,
        periodic=(True, True, True),
        device=device,
    )
    solver = LbmSolver(cfg)
    solver.initialize(ux=u_flow)

    # Create dye field and initialise with a Gaussian pulse at the centre.
    # stripe=1 would inject a checkerboard at x=0 every step; we zero it out
    # so only the Gaussian pulse is advected.
    dye = DyeField((nx, ny, nz), device, stripe=1, decay=1.0)
    dye._stripe = wp.zeros((ny, nz), dtype=wp.float32, device=device)
    sigma = 4.0
    x0, y0, z0 = nx / 2, ny / 2, nz / 2
    xs = np.arange(nx)[:, None, None].astype(np.float64)
    ys = np.arange(ny)[None, :, None].astype(np.float64)
    zs = np.arange(nz)[None, None, :].astype(np.float64)
    # Periodic distance.
    dx = np.minimum(np.abs(xs - x0), nx - np.abs(xs - x0))
    dy = np.minimum(np.abs(ys - y0), ny - np.abs(ys - y0))
    dz = np.minimum(np.abs(zs - z0), nz - np.abs(zs - z0))
    gaussian = np.exp(-(dx**2 + dy**2 + dz**2) / (2 * sigma**2))
    gaussian = gaussian.astype(np.float32)
    # Set the dye field directly (bypass the stripe injection at x=0).
    dye.a = wp.array(gaussian, dtype=wp.float32, device=device)
    dye.b = wp.zeros((nx, ny, nz), dtype=wp.float32, device=device)

    def centre_of_mass(field):
        """Circular (periodic) centre of mass in x, averaged over y,z."""
        total = field.sum()
        if total == 0:
            return 0.0
        # Sum over y,z to get a 1-D x-profile.
        x_profile = field.sum(axis=(1, 2))
        x_coords = np.arange(nx, dtype=np.float64)
        # Circular mean: use atan2 to handle periodic wrap-around.
        theta = 2.0 * np.pi * x_coords / nx
        sin_sum = float((x_profile * np.sin(theta)).sum())
        cos_sum = float((x_profile * np.cos(theta)).sum())
        angle = np.arctan2(sin_sum, cos_sum)
        com = (angle / (2.0 * np.pi)) * nx
        if com < 0:
            com += nx
        return com

    com_initial = centre_of_mass(dye.numpy())
    peak_initial = float(dye.numpy().max())

    # Run the simulation, advecting dye each step.
    clock = time.perf_counter()
    for step in range(1, args.steps + 1):
        solver.step()
        dye.step(solver.u, solver.solid)
        if step % (args.steps // 10) == 0:
            print(f"  step {step}/{args.steps}")
    elapsed = time.perf_counter() - clock

    # Final dye field and centre of mass.
    dye_final = dye.numpy()
    com_final = centre_of_mass(dye_final)
    peak_final = float(dye_final.max())

    # Expected displacement: u_flow * steps (lattice units).
    expected_displacement = u_flow * args.steps
    # Circular displacement: handle periodic wrap-around.
    raw_diff = com_final - com_initial
    actual_displacement = ((raw_diff + nx / 2) % nx) - nx / 2

    error = abs(actual_displacement - expected_displacement)
    rel_error = error / expected_displacement if expected_displacement > 0 else 0.0
    peak_ratio = peak_final / peak_initial if peak_initial > 0 else 0.0

    print("\n" + "=" * 70)
    print("Dye advection in uniform flow: semi-Lagrangian scheme")
    print("=" * 70)
    print(f"{'quantity':>30} {'value':>14}")
    print("-" * 70)
    print(f"{'initial COM x':>30} {com_initial:14.3f}")
    print(f"{'final COM x':>30} {com_final:14.3f}")
    print(f"{'expected displacement':>30} {expected_displacement:14.3f}")
    print(f"{'actual displacement':>30} {actual_displacement:14.3f}")
    print(f"{'abs error':>30} {error:14.3f}")
    print(f"{'relative error':>30} {rel_error:14.3e}")
    print(f"{'peak ratio (final/initial)':>30} {peak_ratio:14.6f}")
    print(f"{'elapsed':>30} {elapsed:13.1f}s")
    print("=" * 70)
    print(f"Reference: Staniforth & Cote (1991), Mon. Wea. Rev. 119, 2206-2223")
    print(f"Expected displacement error < 0.5 cells for smooth velocity field.")


if __name__ == "__main__":
    main()
