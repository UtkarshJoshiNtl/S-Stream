"""Tesla valve diodicity — forward vs reverse flow resistance.

A Tesla valve is a passive microfluidic diode with no moving parts.  Its
effectiveness is measured by the **diodicity**:

    D = ΔP_reverse / ΔP_forward    (at the same flow rate)

or equivalently the flow-rate ratio at the same pressure drop.  D > 1 means
the valve resists reverse flow more than forward flow.

This script simulates a simplified Tesla valve geometry (a series of
offsetting channels that create asymmetric flow resistance) and measures
the pressure drop in both flow directions.

Geometry: a channel with periodic "teeth" (rectangular obstacles) on
alternating walls, creating a zigzag path.  Forward flow (left to right)
has a smoother path; reverse flow (right to left) hits the teeth more
directly.

Reference:
    Fadl, A., Zhang, Z., Geller, S., Tölke, J., Krafczyk, M., & Meyer, D.
    (2009). "The effect of the microfluidic diodicity on the efficiency of
    valve-less rectification micropumps using Lattice Boltzmann Method."
    Microsystem Technologies, 15(9), 1379-1387.
    doi:10.1007/s00542-009-0901-7

    Also: "Highly efficient passive Tesla valves for microfluidic
    applications." Microsystems & Nanoengineering 8, 78 (2022).
    doi:10.1038/s41378-022-00437-4

Run from simulation/:
    python3 validation/tesla_valve.py [--nx 128] [--ny 32] [--steps 50000]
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


def build_tesla_valve(nx, ny, nz, n_teeth=8, tooth_width=4, tooth_height=8):
    """Build a simplified Tesla valve geometry.

    The valve consists of a channel with rectangular teeth protruding from
    alternating top and bottom walls.  Forward flow (left to right) passes
    through a smoother path; reverse flow hits the teeth more directly.

    Returns a boolean solid mask (True = solid).
    """
    solid = np.zeros((nx, ny, nz), dtype=bool)

    # Channel walls (top and bottom).
    wall_thickness = 2
    solid[:, :wall_thickness, :] = True
    solid[:, ny - wall_thickness:, :] = True

    # Teeth: rectangular protrusions from alternating walls.
    # Each tooth spans the full z-depth.
    tooth_spacing = nx // n_teeth
    for i in range(n_teeth):
        x_start = i * tooth_spacing + tooth_spacing // 4
        x_end = x_start + tooth_width
        if i % 2 == 0:
            # Tooth from bottom wall.
            solid[x_start:x_end, wall_thickness:wall_thickness + tooth_height, :] = True
        else:
            # Tooth from top wall.
            solid[x_start:x_end, ny - wall_thickness - tooth_height:ny - wall_thickness, :] = True

    return solid


def run_direction(nx, ny, nz, solid, u_in, tau, steps, direction, device):
    """Run the simulation in one direction and return pressure drop.

    direction: "forward" (inlet x0, outlet x1) or "reverse" (inlet x1, outlet x0).
    """
    if direction == "forward":
        boundaries = {
            "x0": FaceBC(BC_INLET, (u_in, 0.0, 0.0)),
            "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
        }
    else:
        # Reverse: inlet on x1, outlet on x0.  We flip the velocity sign.
        boundaries = {
            "x1": FaceBC(BC_INLET, (-u_in, 0.0, 0.0)),
            "x0": FaceBC(BC_OUTLET_FIXED_DENSITY),
        }

    cfg = LbmConfig(
        shape=(nx, ny, nz),
        tau=tau,
        smagorinsky=0.0,
        inlet_speed=u_in,
        periodic=(False, True, True),
        boundaries=boundaries,
        device=device,
    )
    solver = LbmSolver(cfg, solid)
    solver.initialize()

    clock = time.perf_counter()
    for step in range(1, steps + 1):
        solver.step()
    elapsed = time.perf_counter() - clock

    # Measure pressure drop between inlet and outlet planes.
    rho = solver.density()
    if direction == "forward":
        x_in, x_out = nx // 8, 7 * nx // 8
    else:
        x_in, x_out = 7 * nx // 8, nx // 8

    fluid = ~solid
    rho_in = float(rho[x_in][fluid[x_in]].mean())
    rho_out = float(rho[x_out][fluid[x_out]].mean())
    dp = CS2 * abs(rho_in - rho_out)

    # Mean velocity in the channel centre.
    vel = solver.velocity()
    x_mid = nx // 2
    y_mid = ny // 2
    u_mean = float(vel[x_mid, y_mid, nz // 2, 0])

    return dp, u_mean, elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=32)
    ap.add_argument("--nz", type=int, default=4)
    ap.add_argument("--n-teeth", type=int, default=8)
    ap.add_argument("--tooth-width", type=int, default=4)
    ap.add_argument("--tooth-height", type=int, default=8)
    ap.add_argument("--u", type=float, default=0.01, help="inlet speed (lattice)")
    ap.add_argument("--re", type=float, default=10.0, help="target Re based on channel height")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    nx, ny, nz = args.nx, args.ny, args.nz
    u_in = args.u

    # Viscosity from Re = U*H/nu, where H = ny - 2*wall_thickness.
    wall_thickness = 2
    H = ny - 2 * wall_thickness
    nu = u_in * H / args.re
    tau = 0.5 + nu / CS2

    solid = build_tesla_valve(nx, ny, nz, args.n_teeth, args.tooth_width, args.tooth_height)
    n_solid = int(solid.sum())

    print(f"grid          : {nx} x {ny} x {nz}")
    print(f"teeth         : {args.n_teeth} (width={args.tooth_width}, height={args.tooth_height})")
    print(f"solid cells   : {n_solid} ({100*n_solid/solid.size:.1f}%)")
    print(f"inlet speed   : {u_in}")
    print(f"Re (channel H): {args.re}")
    print(f"nu_lattice    : {nu:.5f}  tau={tau:.5f}")
    print(f"steps         : {args.steps}")
    print(f"device        : {device}")

    # Run forward.
    print("\nRunning forward flow (left to right)...")
    dp_fwd, u_fwd, t_fwd = run_direction(nx, ny, nz, solid, u_in, tau, args.steps, "forward", device)
    print(f"  pressure drop : {dp_fwd:.6e}")
    print(f"  mean velocity : {u_fwd:.6f}")
    print(f"  elapsed       : {t_fwd:.1f}s")

    # Run reverse.
    print("\nRunning reverse flow (right to left)...")
    dp_rev, u_rev, t_rev = run_direction(nx, ny, nz, solid, u_in, tau, args.steps, "reverse", device)
    print(f"  pressure drop : {dp_rev:.6e}")
    print(f"  mean velocity : {u_rev:.6f}")
    print(f"  elapsed       : {t_rev:.1f}s")

    # Diodicity.
    diodicity = dp_rev / dp_fwd if dp_fwd > 0 else 0.0

    print("\n" + "=" * 70)
    print("Tesla valve diodicity")
    print("=" * 70)
    print(f"{'quantity':>30} {'value':>14}")
    print("-" * 70)
    print(f"{'ΔP forward':>30} {dp_fwd:14.6e}")
    print(f"{'ΔP reverse':>30} {dp_rev:14.6e}")
    print(f"{'diodicity (ΔP_rev/ΔP_fwd)':>30} {diodicity:14.3f}")
    print(f"{'U forward':>30} {u_fwd:14.6f}")
    print(f"{'U reverse':>30} {u_rev:14.6f}")
    print("=" * 70)
    print(f"Reference: Fadl et al. (2009), Microsystem Technologies 15, 1379-1387")
    print(f"D > 1 means the valve resists reverse flow more than forward.")
    print(f"Note: This is a simplified 2-D Tesla valve geometry. Real Tesla")
    print(f"valves have optimized 3-D geometries with higher diodicity.")


if __name__ == "__main__":
    main()
