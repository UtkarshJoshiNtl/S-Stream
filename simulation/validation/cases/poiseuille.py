"""Plane Poiseuille flow against the exact parabolic profile.

A body force drives flow between two no-slip walls; the domain is periodic
along the streamwise and spanwise axes.  The steady solution is

    u(y) = G / (2 nu) * (y - y_wall_low) * (y_wall_high - y)

with half-way bounce-back placing the walls at ``y = 0.5`` and
``y = ny - 1.5``.  The test fixes viscosity, forcing and wall position, so a
wrong relaxation time, a missing Guo force term, or a misplaced wall plane all
appear as profile error.
"""

from __future__ import annotations

import numpy as np

from validation.harness import Quantity

from ._common import run_steps, work_units

TAU = 0.65
TARGET_SPEED = 0.04


class PoiseuilleCase:
    name = "poiseuille"
    category = "exact-solution"
    reference_source = (
        "Plane Poiseuille solution with half-way bounce-back; "
        "White, Viscous Fluid Flow, 3rd ed."
    )
    tolerance_id = "poiseuille"

    def __init__(self, *, device: str | None = None) -> None:
        self.device = device
        self.last_device: str | None = None
        self.last_work_units = 0
        self._applied_force = 0.0

    def run(self, *, quick: bool = False) -> dict[str, Quantity]:
        from sstream.lattice import CS2
        from sstream.lbm import LbmConfig, LbmSolver

        nx = nz = 4
        ny = 16 if quick else 20
        steps = 8000 if quick else 12000

        nu = CS2 * (TAU - 0.5)
        height = ny - 2
        force = 8.0 * nu * TARGET_SPEED / (height * height)

        solid = np.zeros((nx, ny, nz), dtype=bool)
        solid[:, 0, :] = True
        solid[:, -1, :] = True

        solver = LbmSolver(
            LbmConfig(
                shape=(nx, ny, nz),
                tau=TAU,
                smagorinsky=0.0,
                body_force=(force, 0.0, 0.0),
                periodic=(True, False, True),
                device=self.device,
            ),
            solid,
        )
        run_steps(solver, steps)
        self.last_device = solver.device
        self.last_work_units = work_units(steps, (nx, ny, nz))

        u = solver.velocity()[nx // 2, :, nz // 2, 0].astype(np.float64)
        y = np.arange(ny, dtype=np.float64)
        fluid = (y >= 1) & (y <= ny - 2)
        exact = force / (2.0 * nu) * (y - 0.5) * (ny - 1.5 - y)
        peak = float(np.max(exact[fluid]))

        profile_error = float(np.max(np.abs(u[fluid] - exact[fluid])) / peak)

        self._applied_force = force * nx * height * nz
        wall_force = float(solver.total_wall_force()[0])
        force_balance_error = float(
            abs(wall_force - self._applied_force) / abs(self._applied_force)
        )

        symmetry_error = float(np.max(np.abs(u[fluid][::-1] - u[fluid])))

        return {
            "profile_error": Quantity(profile_error, "1"),
            "force_balance_error": Quantity(force_balance_error, "1"),
            "symmetry_error": Quantity(symmetry_error, "lattice"),
        }

    def assertions(self, values, tolerances):
        from validation.harness import make_assertion

        references = {
            "profile_error": 0.0,
            "force_balance_error": 0.0,
            "symmetry_error": 0.0,
        }
        return [
            make_assertion(
                case=self.name,
                quantity=name,
                value=quantity.value,
                reference=references[name],
                tolerance=tolerances[name],
                uncertainty=quantity.uncertainty,
            )
            for name, quantity in values.items()
        ]
