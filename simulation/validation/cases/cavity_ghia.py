"""Lid-driven cavity at Re = 100 against Ghia, Ghia & Shin (1982).

The cavity is two-dimensional: no-slip walls on three sides, a lid moving in
+x on the fourth, and periodic boundaries across a thin depth.  The
centreline profiles are compared with Tables I and II of the benchmark.
"""

from __future__ import annotations

import numpy as np

from validation.harness import Quantity

from ._common import run_steps, work_units

RE = 100.0
LID_SPEED = 0.05

# Ghia et al. (1982), Table I: u along the vertical centreline x = 0.5,
# normalised by the lid speed, Re = 100.  y runs from the bottom wall (0) to
# the lid (1).
GHIA_Y = np.array(
    [
        1.0000,
        0.9766,
        0.9688,
        0.9609,
        0.9531,
        0.8516,
        0.7344,
        0.6172,
        0.5000,
        0.4531,
        0.2813,
        0.1719,
        0.1016,
        0.0703,
        0.0625,
        0.0547,
        0.0000,
    ]
)
GHIA_U_RE100 = np.array(
    [
        1.00000,
        0.84123,
        0.78871,
        0.73722,
        0.68717,
        0.23151,
        0.00332,
        -0.13641,
        -0.20581,
        -0.21090,
        -0.15662,
        -0.10150,
        -0.06434,
        -0.04775,
        -0.04192,
        -0.03717,
        0.00000,
    ]
)

# Ghia et al. (1982), Table II: v along the horizontal centreline y = 0.5,
# normalised by the lid speed, Re = 100.  x runs from the left wall (0) to the
# right wall (1).
GHIA_X = np.array(
    [
        1.0000,
        0.9688,
        0.9609,
        0.9531,
        0.9453,
        0.9063,
        0.8594,
        0.8047,
        0.5000,
        0.2344,
        0.2266,
        0.1563,
        0.0938,
        0.0781,
        0.0703,
        0.0625,
        0.0000,
    ]
)
GHIA_V_RE100 = np.array(
    [
        0.00000,
        -0.05906,
        -0.07391,
        -0.08864,
        -0.10313,
        -0.16914,
        -0.22445,
        -0.24533,
        0.05454,
        0.17527,
        0.17507,
        0.16077,
        0.12317,
        0.10890,
        0.10091,
        0.09233,
        0.00000,
    ]
)


class CavityGhiaCase:
    name = "cavity_ghia_100"
    category = "literature-benchmark"
    reference_source = (
        "Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411, Tables I-II, Re=100"
    )
    tolerance_id = "cavity_ghia_100"

    def __init__(self, *, device: str | None = None) -> None:
        self.device = device
        self.last_device: str | None = None
        self.last_work_units = 0

    def run(self, *, quick: bool = False) -> dict[str, Quantity]:
        from sstream.lattice import CS2
        from sstream.lbm import (
            BC_WALL_MOVING,
            BC_WALL_NOSLIP,
            FaceBC,
            LbmConfig,
            LbmSolver,
        )

        n = 96 if quick else 128
        nz = 4
        steps = 30000 if quick else 80000

        nu_lattice = LID_SPEED * n / RE
        tau = 0.5 + nu_lattice / CS2

        solver = LbmSolver(
            LbmConfig(
                shape=(n, n, nz),
                tau=tau,
                smagorinsky=0.0,
                periodic=(False, False, True),
                boundaries={
                    "y1": FaceBC(BC_WALL_MOVING, (LID_SPEED, 0.0, 0.0)),
                    "y0": FaceBC(BC_WALL_NOSLIP),
                    "x0": FaceBC(BC_WALL_NOSLIP),
                    "x1": FaceBC(BC_WALL_NOSLIP),
                },
                device=self.device,
            )
        )
        run_steps(solver, steps)
        self.last_device = solver.device
        self.last_work_units = work_units(steps, (n, n, nz))

        velocity = solver.velocity()
        centre = n // 2
        z_c = nz // 2
        cells = (np.arange(n, dtype=np.float64) + 0.5) / n

        u_vertical = velocity[centre, :, z_c, 0].astype(np.float64) / LID_SPEED
        u_interp = np.interp(GHIA_Y, cells, u_vertical)
        u_residual = u_interp - GHIA_U_RE100
        u_error = float(np.max(np.abs(u_residual)))

        v_horizontal = velocity[:, centre, z_c, 1].astype(np.float64) / LID_SPEED
        v_interp = np.interp(GHIA_X, cells, v_horizontal)
        v_residual = v_interp - GHIA_V_RE100
        v_error = float(np.max(np.abs(v_residual)))

        return {
            "centerline_u_error": Quantity(u_error, "1", float(np.std(u_residual))),
            "centerline_v_error": Quantity(v_error, "1", float(np.std(v_residual))),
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
