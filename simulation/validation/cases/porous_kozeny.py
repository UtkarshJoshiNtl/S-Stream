"""Permeability of a random sphere porous medium vs Kozeny-Carman.

Darcy's law for flow through a porous medium:

    U = -(k / mu) * dp/dx        =>        k = U * mu * L / dp

with mu = nu (rho=1) in lattice units, U the *superficial* (cross-section
averaged) velocity, L the length between pressure-measurement planes, and
dp = cs2*(rho_in-rho_out) the pressure drop (LBM pressure p = cs2*rho has
units of velocity^2).

The Kozeny-Carman correlation for a packed bed of spheres:

    k = d_p^2 * phi^3 / (180 * (1-phi)^2)

where d_p is the particle diameter and phi the porosity (fluid fraction).

Setup: random spheres (radius r cells) as obstacles in a channel, inlet on
x0, fixed-density outlet on x1, periodic y/z.  Porosity is set by thinning.

Run from simulation/:
    python -m pytest simulation/validation/ -k test_porous_kozeny -v
"""
from __future__ import annotations

import numpy as np

from validation.harness import Quantity

from sstream.spec import random_porous_mask
from ._common import run_steps, work_units


class PorousKozenyCase:
    name = "porous_kozeny"
    category = "experimental"
    reference_source = (
        "Kozeny-Carman correlation for packed beds of spheres; "
        "superficial velocity required for k = U * nu * L / dp"
    )
    tolerance_id = "porous_kozeny"

    def __init__(self, *, device: str | None = None) -> None:
        self.device = device
        self.last_device: str | None = None
        self.last_work_units = 0

    def run(self, *, quick: bool = False) -> dict[str, Quantity]:
        from sstream.lbm import (
            BC_INLET,
            BC_OUTLET_FIXED_DENSITY,
            FaceBC,
            LbmConfig,
            LbmSolver,
        )

        # The permeability ratio only becomes mesh-converged once the sphere
        # diameter spans several cells, so quick mode uses the same geometry as
        # full mode and only trims the step count (the run is converged by
        # ~4000 steps).  A coarser quick grid gave a spurious ~0.56 ratio.
        nx, ny, nz = 96, 48, 48
        r = 4.0
        porosity = 0.7
        u_in = 0.02
        re_target = 1.0
        steps = 4000 if quick else 20000

        # Build solid mask independently (numpy array, avoids warp issues).
        solid = random_porous_mask(
            (nx, ny, nz),
            radius=r,
            porosity=porosity,
            seed=0,
            flow_axis=0,
        )
        n_solid = int(solid.sum())
        actual_porosity = 1.0 - n_solid / solid.size

        # Build LBM config with this solid.
        nu_lattice = u_in * (2 * r) / re_target
        tau = 0.5 + nu_lattice / (1.0 / 3.0)

        cfg = LbmConfig(
            shape=(nx, ny, nz),
            tau=tau,
            smagorinsky=0.0,
            periodic=(False, True, True),
            boundaries={
                "x0": FaceBC(BC_INLET, (u_in, 0.0, 0.0)),
                "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
            },
            device=self.device,
        )
        solver = LbmSolver(cfg, solid)
        run_steps(solver, steps)
        self.last_device = solver.device
        self.last_work_units = work_units(steps, (nx, ny, nz))

        # Measure pressure and velocity in the interior region.
        rho = solver.density()
        vel = solver.velocity()
        x_in = nx // 4
        x_out = 3 * nx // 4
        L = x_out - x_in

        # Kozeny-Carman and Darcy's law are written in terms of the
        # *superficial* velocity: the volumetric flow rate divided by the total
        # cross-sectional area, i.e. the mean over all cells including solid.
        # Using the pore velocity instead would overestimate the permeability
        # by a factor of 1/porosity.
        fluid = ~solid
        u_superficial = float(vel[x_in : x_out + 1, :, :, 0].mean())

        # Pressure drop.
        rho_in = float(rho[x_in][fluid[x_in]].mean())
        rho_out = float(rho[x_out][fluid[x_out]].mean())
        dp = 1.0 / 3.0 * (rho_in - rho_out)  # cs2 = 1/3

        # Darcy's law: k = U * nu * L / dp
        k_sim = u_superficial * nu_lattice * L / dp if dp > 0 else 0.0

        # Kozeny-Carman in lattice units.
        k_kc = (2 * r) ** 2 * actual_porosity ** 3 / (180.0 * (1.0 - actual_porosity) ** 2)

        # Ratio of simulated to theoretical.
        ratio = k_sim / k_kc if k_kc > 0 else float("nan")

        return {
            "permeability_ratio": Quantity(ratio, "1"),
            "permeability_ratio_error": Quantity(ratio - 1.0, "1"),
        }

    def assertions(self, values, tolerances):
        from validation.harness import make_assertion

        # The permeability ratio should be within 10% of 1.0 (i.e., |ratio - 1| <= 0.1)
        return [
            make_assertion(
                case=self.name,
                quantity="permeability_ratio_error",
                value=values["permeability_ratio_error"].value,
                reference=0.0,
                tolerance=tolerances["permeability_ratio_error"],
                uncertainty=values["permeability_ratio_error"].uncertainty,
            )
        ]