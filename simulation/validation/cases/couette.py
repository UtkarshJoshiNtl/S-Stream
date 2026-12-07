"""Plane Couette flow against the exact linear profile.

The top wall moves at a prescribed speed in x, the bottom wall is stationary,
and the flow is periodic in x and z.  The exact steady solution is linear
between the two mid-link wall planes.  This exercises the moving-wall boundary
condition and the shear response of the collision operator.
"""

from __future__ import annotations

import numpy as np

from validation.harness import Quantity

from ._common import run_steps, work_units

TAU = 0.8
WALL_SPEED = 0.05


class CouetteCase:
    name = "couette"
    category = "exact-solution"
    reference_source = (
        "Plane Couette linear profile with half-way bounce-back; "
        "White, Viscous Fluid Flow, 3rd ed., Section 3-2"
    )
    tolerance_id = "couette"

    def __init__(self, *, device: str | None = None) -> None:
        self.device = device
        self.last_device: str | None = None
        self.last_work_units = 0

    def run(self, *, quick: bool = False) -> dict[str, Quantity]:
        from sstream.lbm import (
            BC_WALL_MOVING,
            BC_WALL_NOSLIP,
            FaceBC,
            LbmConfig,
            LbmSolver,
        )

        nx, nz = 8, 4
        ny = 16 if quick else 32
        steps = 8000 if quick else 20000

        solver = LbmSolver(
            LbmConfig(
                shape=(nx, ny, nz),
                tau=TAU,
                smagorinsky=0.0,
                periodic=(True, False, True),
                boundaries={
                    "y0": FaceBC(BC_WALL_NOSLIP),
                    "y1": FaceBC(BC_WALL_MOVING, (WALL_SPEED, 0.0, 0.0)),
                },
                device=self.device,
            )
        )
        run_steps(solver, steps)
        self.last_device = solver.device
        self.last_work_units = work_units(steps, (nx, ny, nz))

        velocity = solver.velocity()
        profile = velocity[nx // 2, :, nz // 2, :].astype(np.float64)
        y = np.arange(ny, dtype=np.float64)
        # Walls sit half a link outside the first and last cell centres.
        exact = WALL_SPEED * (y + 0.5) / ny

        profile_error = float(np.max(np.abs(profile[:, 0] - exact)) / WALL_SPEED)
        transverse_speed = float(
            max(np.max(np.abs(profile[:, 1])), np.max(np.abs(profile[:, 2])))
            / WALL_SPEED
        )

        return {
            "profile_error": Quantity(profile_error, "1"),
            "transverse_speed": Quantity(transverse_speed, "1"),
        }

    def assertions(self, values, tolerances):
        from validation.harness import make_assertion

        return [
            make_assertion(
                case=self.name,
                quantity=name,
                value=quantity.value,
                reference=0.0,
                tolerance=tolerances[name],
                uncertainty=quantity.uncertainty,
            )
            for name, quantity in values.items()
        ]
