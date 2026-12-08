"""Stokes drag on a sphere in a channel with confinement correction.

Uniform flow past a sphere in the Stokes regime (Re << 1), where

    Cd = 24 / Re          (Stokes 1851)

Setup: sphere (procedural solid) in a channel, inlet velocity U on x0,
fixed-density outlet on x1, periodic y/z.  The periodic cross-section means
the sphere interacts with its periodic images (finite-domain confinement), so
``Cd = 24/Re`` is only an unconfined reference; we apply a documented
confinement factor and report both raw and corrected values.

The confinement correction follows the first-order Haberman-Sayre style
image-system scaling.  Wall proximity *increases* the drag on a sphere on the
channel centreline; for a channel of height ``H`` the first-order correction
is ``(1 + k d/H)`` with ``k ~= 2.1``.  This is an approximate correction, so
the case is Tier C rather than an exact-solution Tier A claim; both the raw
and corrected values are reported.

Drag is the x-component of the total force on the solid cells.

Reference:
    - Stokes, G. G. (1851). On the effect of the internal friction of fluids
      on the motion of pendulums. Transactions of the Cambridge Philosophical
      Society, 9, 81-100.
    - Happel, J. & Brenner, H. (1983). Low Reynolds Number Hydrodynamics.
"""
from __future__ import annotations

import numpy as np

from validation.harness import Quantity

from ._common import run_steps, work_units


class StokesSphereCase:
    name = "stokes_sphere"
    category = "exact-solution"
    reference_source = (
        "Stokes (1851); unconfined Cd = 24/Re with documented confinement "
        "correction for a finite-height channel"
    )
    tolerance_id = "stokes_sphere"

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

        if quick:
            nx, ny, nz = 64, 32, 32
            d = 8.0
            u_in = 0.02
            re_target = 0.5
            steps = 8000
        else:
            nx, ny, nz = 128, 64, 64
            d = 16.0
            u_in = 0.02
            re_target = 0.5
            steps = 30000

        r = d / 2.0
        cx = 0.4 * nx
        cy, cz = ny / 2.0, nz / 2.0

        # Build the sphere mask directly (the standalone script's geometry).
        xs = np.arange(nx)[:, None, None]
        ys = np.arange(ny)[None, :, None]
        zs = np.arange(nz)[None, None, :]
        solid = (xs - cx) ** 2 + (ys - cy) ** 2 + (zs - cz) ** 2 <= r**2

        nu_lattice = u_in * d / re_target
        tau = 0.5 + nu_lattice / (1.0 / 3.0)

        solver = LbmSolver(
            LbmConfig(
                shape=(nx, ny, nz),
                tau=tau,
                smagorinsky=0.0,
                periodic=(False, True, True),
                boundaries={
                    "x0": FaceBC(BC_INLET, (u_in, 0.0, 0.0)),
                    "x1": FaceBC(BC_OUTLET_FIXED_DENSITY),
                },
                device=self.device,
            ),
            solid,
        )
        run_steps(solver, steps)
        self.last_device = solver.device
        self.last_work_units = work_units(steps, (nx, ny, nz))

        # Steady drag on the sphere (Stokes flow has settled by this point).
        drag = float(solver.total_wall_force()[0])

        area = np.pi * r**2
        dyn = 0.5 * u_in**2
        cd_measured = drag / (dyn * area) if dyn * area > 0 else 0.0

        # Unconfined Stokes reference.
        cd_unconfined = 24.0 / re_target

        # Documented first-order confinement correction for a sphere in a
        # channel: wall proximity *increases* drag.  The O(d/H) coefficient
        # for a centred sphere between parallel walls is ~2.1 (Haberman &
        # Sayre; Happel & Brenner).  This is approximate, so the case is
        # Tier C, not an exact-solution Tier A claim.
        confinement_factor = 1.0 + 2.1 * (d / ny)
        cd_corrected = cd_unconfined * confinement_factor

        # Assertion metric: distance between the measured drag and the
        # confinement-corrected reference.  The raw unconfined value is
        # reported but is not a fair target at finite blockage.
        rel_error = abs(cd_measured - cd_corrected) / cd_corrected

        return {
            "cd_measured": Quantity(cd_measured, "1"),
            "cd_unconfined": Quantity(cd_unconfined, "1"),
            "cd_corrected": Quantity(cd_corrected, "1"),
            "confinement_factor": Quantity(confinement_factor, "1"),
            "drag_coefficient_error": Quantity(rel_error, "1"),
        }

    def assertions(self, values, tolerances):
        from validation.harness import make_assertion

        return [
            make_assertion(
                case=self.name,
                quantity="drag_coefficient_error",
                value=values["drag_coefficient_error"].value,
                reference=0.0,
                tolerance=tolerances["drag_coefficient_error"],
                uncertainty=values["drag_coefficient_error"].uncertainty,
                provenance={
                    "cd_measured": values["cd_measured"].value,
                    "cd_unconfined": values["cd_unconfined"].value,
                    "cd_corrected": values["cd_corrected"].value,
                    "confinement_factor": values["confinement_factor"].value,
                },
            ),
        ]