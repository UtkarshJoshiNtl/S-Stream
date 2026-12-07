"""Taylor-Green vortex against the exact decaying Navier-Stokes solution.

On a periodic square domain the velocity field

    u = -cos(kx) sin(ky) A exp(-nu k^2 t)
    v =  sin(kx) cos(ky) A exp(-nu k^2 t)

is an exact solution of the incompressible Navier-Stokes equations.  The
nonlinear and pressure terms cancel, so the only dynamics are viscous decay.
This isolates the collision operator, the equilibrium, and the periodic
boundaries.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from validation.harness import Quantity

from ._common import periodic_divergence, run_steps, work_units

TAU = 0.8
AMPLITUDE = 0.02


@wp.kernel
def _init_tg_kernel(
    f: wp.array4d(dtype=wp.float32),
    solid: wp.array3d(dtype=wp.uint8),
    dirs: wp.array1d(dtype=wp.vec3i),
    weights: wp.array1d(dtype=wp.float32),
    rho_field: wp.array3d(dtype=wp.float32),
    u_field: wp.array3d(dtype=wp.vec3),
    ux: wp.array3d(dtype=wp.float32),
    uy: wp.array3d(dtype=wp.float32),
    uz: wp.array3d(dtype=wp.float32),
    cs2: float,
):
    """Set populations to equilibrium with a spatially varying velocity."""
    x, y, z = wp.tid()
    ux_val = ux[x, y, z]
    uy_val = uy[x, y, z]
    uz_val = uz[x, y, z]
    rho_field[x, y, z] = 1.0
    u_field[x, y, z] = wp.vec3(ux_val, uy_val, uz_val)
    if solid[x, y, z] != wp.uint8(0):
        u_field[x, y, z] = wp.vec3(0.0, 0.0, 0.0)
        for i in range(19):
            f[i, x, y, z] = 0.0
        return
    speed2 = ux_val * ux_val + uy_val * uy_val + uz_val * uz_val
    for i in range(19):
        c = dirs[i]
        cu = float(c[0]) * ux_val + float(c[1]) * uy_val + float(c[2]) * uz_val
        f[i, x, y, z] = weights[i] * (
            1.0 + cu / cs2 + 0.5 * cu * cu / (cs2 * cs2) - 0.5 * speed2 / cs2
        )


def tg_velocity(
    nx: int,
    ny: int,
    nz: int,
    amplitude: float,
    decay: float,
    t: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Taylor-Green velocity at lattice time ``t``."""
    x = np.arange(nx)[:, None, None].astype(np.float64)
    y = np.arange(ny)[None, :, None].astype(np.float64)
    px = 2.0 * np.pi * (x + 0.5) / nx
    py = 2.0 * np.pi * (y + 0.5) / ny
    factor = amplitude * np.exp(-decay * t)
    ux = np.broadcast_to(-np.cos(px) * np.sin(py) * factor, (nx, ny, nz)).copy()
    uy = np.broadcast_to(np.sin(px) * np.cos(py) * factor, (nx, ny, nz)).copy()
    uz = np.zeros((nx, ny, nz), dtype=np.float64)
    return ux, uy, uz


class TaylorGreenCase:
    name = "taylor_green"
    category = "exact-solution"
    reference_source = (
        "Taylor & Green (1937), Proc. R. Soc. Lond. A 158, 499-521"
    )
    tolerance_id = "taylor_green"

    def __init__(self, *, device: str | None = None) -> None:
        self.device = device
        self.last_device: str | None = None
        self.last_work_units = 0

    def run(self, *, quick: bool = False) -> dict[str, Quantity]:
        from sstream.lattice import CS2
        from sstream.lbm import LbmConfig, LbmSolver

        n = 32 if quick else 64
        nz = 4
        steps = 200 if quick else 500
        nx = ny = n

        nu = CS2 * (TAU - 0.5)
        k2 = (2.0 * np.pi / nx) ** 2 + (2.0 * np.pi / ny) ** 2
        decay = nu * k2

        solver = LbmSolver(
            LbmConfig(
                shape=(nx, ny, nz),
                tau=TAU,
                smagorinsky=0.0,
                periodic=(True, True, True),
                device=self.device,
            )
        )

        ux0, uy0, uz0 = tg_velocity(nx, ny, nz, AMPLITUDE, decay, 0)
        wp.launch(
            _init_tg_kernel,
            dim=solver.shape,
            inputs=[
                solver.f,
                solver.solid,
                solver._dirs,
                solver._weights,
                solver.rho,
                solver.u,
                wp.array(ux0.astype(np.float32), dtype=wp.float32, device=self.device),
                wp.array(uy0.astype(np.float32), dtype=wp.float32, device=self.device),
                wp.array(uz0.astype(np.float32), dtype=wp.float32, device=self.device),
                CS2,
            ],
            device=self.device,
        )
        solver.steps = 0

        run_steps(solver, steps)
        self.last_device = solver.device
        self.last_work_units = work_units(steps, (nx, ny, nz))

        final = solver.velocity().astype(np.float64)
        ux_ex, uy_ex, _ = tg_velocity(nx, ny, nz, AMPLITUDE, decay, steps)

        ke_sim = 0.5 * float(np.sum(final[..., 0] ** 2 + final[..., 1] ** 2))
        ke_ex = 0.5 * float(np.sum(ux_ex**2 + uy_ex**2))
        energy_ratio = ke_sim / ke_ex if ke_ex > 0.0 else 0.0

        divergence = periodic_divergence(final)
        divergence_rms = float(np.sqrt(np.mean(divergence**2)))

        return {
            "kinetic_energy_ratio": Quantity(energy_ratio, "1"),
            "divergence_rms": Quantity(divergence_rms, "lattice"),
        }

    def assertions(self, values, tolerances):
        from validation.harness import make_assertion

        references = {
            "kinetic_energy_ratio": 1.0,
            "divergence_rms": 0.0,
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
