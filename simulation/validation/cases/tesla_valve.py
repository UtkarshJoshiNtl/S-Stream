"""Tesla valve diodicity — forward vs reverse flow resistance.

A Tesla valve is a passive microfluidic diode with no moving parts.  Its
effectiveness is measured by the **diodicity**:

    D = ΔP_reverse / ΔP_forward    (at the same flow rate)

or equivalently the flow-rate ratio at the same pressure drop.  D > 1 means
the valve resists reverse flow more than forward flow.

This script simulates a simplified Tesla valve geometry (a series of
offsetting channels that create asymmetric flow resistance) and measures
the diodicity.

Geometry: a channel with periodic "teeth" (rectangular obstacles) on
alternating walls, creating a zigzag path.  Forward flow (left to right)
has a smoother path; reverse flow (right to left) hits the teeth more directly.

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
    python -m pytest simulation/validation/ -k test_tesla_valve -v
"""
from __future__ import annotations

import numpy as np

from validation.harness import Quantity

from ._common import run_steps, work_units


def _build_solid(nx, ny, nz, n_teeth, tooth_width, tooth_height):
    """Build a Tesla valve geometry with rectangular teeth on alternating walls."""
    solid = np.zeros((nx, ny, nz), dtype=bool)

    # Channel walls.
    wall_thickness = 2
    solid[:, :wall_thickness, :] = True
    solid[:, ny - wall_thickness:, :] = True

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


def _run_direction(solid, nx, ny, nz, u_in, tau, steps, direction, device):
    """Run a Tesla valve simulation in one direction and return pressure drop."""
    from sstream.lbm import (
        BC_INLET,
        BC_OUTLET_FIXED_DENSITY,
        FaceBC,
        LbmConfig,
        LbmSolver,
    )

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
        periodic=(False, True, True),
        boundaries=boundaries,
        device=device,
    )
    solver = LbmSolver(cfg, solid)
    solver.initialize()

    run_steps(solver, steps)

    # Measure pressure drop between inlet and outlet planes.
    rho = solver.density()
    if direction == "forward":
        x_in, x_out = nx // 8, 7 * nx // 8
    else:
        x_in, x_out = 7 * nx // 8, nx // 8

    fluid = ~np.asarray(solid)
    rho_in = float(rho[x_in][fluid[x_in]].mean())
    rho_out = float(rho[x_out][fluid[x_out]].mean())
    dp = 1.0 / 3.0 * abs(rho_in - rho_out)  # cs2 = 1/3

    # Mean velocity in the channel centre (used as flow-rate proxy).
    x_mid = nx // 2
    y_mid = ny // 2
    u_mean = float(solver.velocity()[x_mid, y_mid, nz // 2, 0])

    return dp, u_mean


class TeslaValveCase:
    name = "tesla_valve"
    category = "experimental"
    reference_source = (
        "Fadl et al. (2009); diodicity D = ΔP_rev/ΔP_fwd at Q=const; "
        "Tier D: qualitative geometry comparison, no exact reference tolerance."
    )
    tolerance_id = "tesla_valve"

    def __init__(self, *, device: str | None = None) -> None:
        self.device = device
        self.last_device: str | None = None
        self.last_work_units = 0

    def run(self, *, quick: bool = False) -> dict[str, Quantity]:
        if quick:
            nx, ny, nz = 48, 16, 4
            n_teeth = 4
            tooth_width = 3
            tooth_height = 4
            u_in = 0.02
            re_target = 5.0
            steps = 3000
        else:
            nx, ny, nz = 96, 32, 4
            n_teeth = 8
            tooth_width = 4
            tooth_height = 8
            u_in = 0.01
            re_target = 5.0
            steps = 10000

        solid = _build_solid(nx, ny, nz, n_teeth, tooth_width, tooth_height)

        # Viscosity from Re = U * H / nu, where H = ny - 2*wall_thickness.
        wall_thickness = 2
        H = ny - 2 * wall_thickness
        nu_lattice = u_in * H / re_target
        tau = 0.5 + nu_lattice / (1.0 / 3.0)

        device = self.device or "cpu"
        self.last_device = device

        # Run forward.
        dp_fwd, u_fwd = _run_direction(solid, nx, ny, nz, u_in, tau, steps, "forward", device)

        # Run reverse.
        dp_rev, u_rev = _run_direction(solid, nx, ny, nz, u_in, tau, steps, "reverse", device)

        # Two full solves (forward + reverse).
        self.last_work_units = work_units(2 * steps, (nx, ny, nz))

        # Diodicity: D = ΔP_reverse / ΔP_forward
        diodicity = dp_rev / dp_fwd if dp_fwd > 0 else float("nan")

        # One-sided Tier-D check encoded as an error metric: zero when the
        # valve resists reverse flow at least as much as forward flow
        # (D >= 1), positive when it is reversed (D < 1).
        diodicity_error = max(0.0, 1.0 - diodicity) if np.isfinite(diodicity) else 1.0

        return {
            "pressure_drop_forward": Quantity(dp_fwd, "1"),
            "pressure_drop_reverse": Quantity(dp_rev, "1"),
            "diodicity": Quantity(diodicity, "1"),
            "diodicity_error": Quantity(diodicity_error, "1"),
            "mean_velocity_forward": Quantity(u_fwd, "1"),
            "mean_velocity_reverse": Quantity(u_rev, "1"),
        }

    def assertions(self, values, tolerances):
        from validation.harness import make_assertion

        # Tier D: qualitative.  D >= 1 means the valve resists reverse flow
        # more than forward flow, which is what the geometry is for.
        return [
            make_assertion(
                case=self.name,
                quantity="diodicity_error",
                value=values["diodicity_error"].value,
                reference=0.0,
                tolerance=tolerances["diodicity_error"],
                uncertainty=values["diodicity_error"].uncertainty,
                provenance={
                    "diodicity": values["diodicity"].value,
                    "pressure_drop_forward": values["pressure_drop_forward"].value,
                    "pressure_drop_reverse": values["pressure_drop_reverse"].value,
                },
            )
        ]