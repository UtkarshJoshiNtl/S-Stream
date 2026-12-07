"""One converter between SI and the solver's lattice units.

The LBM solver is dimensionless: it advances *lattice* velocity, density, and
time.  Everything a consumer sees (files, report card, CLI) must be in one
consistent system, or numbers silently mix.  :class:`UnitConverter` is the
only place that knows the scale factors:

======================  =====================================================
quantity                conversion
======================  =====================================================
length                  ``x_phys = x_lat * dx``
time                    ``t_phys = t_lat * dt``
velocity                ``u_phys = u_lat * dx / dt``
pressure                ``p_phys = p_lat * rho_ref * (dx/dt)^2``
force                   ``F_phys = F_lat * rho_ref * dx^4 / dt^2``
vorticity               ``omega_phys = omega_lat / dt``
density                 ``rho_phys = rho_lat * rho_ref``
======================  =====================================================

``p_lat = cs^2 rho_lat`` with ``cs^2 = 1/3`` is the lattice equation of state,
and ``rho_ref`` is the physical density the lattice ``rho = 1`` represents.
Vorticity is per *lattice step* here; a curl computed on lattice velocity and
lattice spacing is already in those units.

The converter is constructed from a :class:`~sstream.lattice.LatticeUnits`
(the record of ``dx``, ``dt``, ``tau``) plus the fluid's physical density.
Every conversion has an inverse, and ``tests/test_units.py`` round-trips each
one and audits dynamic pressure and solid-body-rotation vorticity in both
systems.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lattice import CS2, LatticeUnits


def _scale(value: float | np.ndarray, factor: float) -> float | np.ndarray:
    """Multiply a scalar or array, returning a float for scalar input."""
    result = np.asarray(value) * factor
    return float(result) if result.ndim == 0 else result


@dataclass(frozen=True)
class UnitConverter:
    """SI <-> lattice scale factors for one run."""

    dx: float
    dt: float
    density_ref: float = 1.0
    tau: float = 0.5
    u_lattice: float = 0.0

    def __post_init__(self) -> None:
        if self.dx <= 0.0:
            raise ValueError("dx must be positive")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.density_ref <= 0.0:
            raise ValueError("density_ref must be positive")
        object.__setattr__(self, "dx", float(self.dx))
        object.__setattr__(self, "dt", float(self.dt))
        object.__setattr__(self, "density_ref", float(self.density_ref))
        object.__setattr__(self, "tau", float(self.tau))
        object.__setattr__(self, "u_lattice", float(self.u_lattice))

    @classmethod
    def from_units(
        cls,
        units: LatticeUnits,
        density_ref: float = 1.0,
    ) -> UnitConverter:
        """Build a converter from the solver's unit selection."""
        return cls(
            dx=units.dx,
            dt=units.dt,
            density_ref=density_ref,
            tau=units.tau,
            u_lattice=units.u_lattice,
        )

    # -- scales ------------------------------------------------------------
    @property
    def velocity_scale(self) -> float:
        """Metres per second per lattice velocity unit."""
        return self.dx / self.dt

    @property
    def pressure_scale(self) -> float:
        """Pascals per lattice pressure unit."""
        return self.density_ref * self.velocity_scale**2

    @property
    def force_scale(self) -> float:
        """Newtons per lattice force unit."""
        return self.density_ref * self.dx**4 / self.dt**2

    @property
    def vorticity_scale(self) -> float:
        """Inverse seconds per lattice vorticity unit (per step)."""
        return 1.0 / self.dt

    @property
    def nu_lattice(self) -> float:
        """Lattice kinematic viscosity implied by the selected ``tau``."""
        return float(CS2) * (self.tau - 0.5)

    # -- conversions -------------------------------------------------------
    def length(self, lattice: float | np.ndarray) -> float | np.ndarray:
        return _scale(lattice, self.dx)

    def to_length(self, physical: float | np.ndarray) -> float | np.ndarray:
        return _scale(physical, 1.0 / self.dx)

    def time(self, lattice: float | np.ndarray) -> float | np.ndarray:
        return _scale(lattice, self.dt)

    def to_time(self, physical: float | np.ndarray) -> float | np.ndarray:
        return _scale(physical, 1.0 / self.dt)

    def velocity(self, lattice: float | np.ndarray) -> float | np.ndarray:
        return _scale(lattice, self.velocity_scale)

    def to_velocity(self, physical: float | np.ndarray) -> float | np.ndarray:
        return _scale(physical, 1.0 / self.velocity_scale)

    def pressure(self, lattice: float | np.ndarray) -> float | np.ndarray:
        """Lattice pressure (``cs^2 rho_lat``) to pascal."""
        return _scale(lattice, self.pressure_scale)

    def to_pressure(self, physical: float | np.ndarray) -> float | np.ndarray:
        return _scale(physical, 1.0 / self.pressure_scale)

    def pressure_from_density(
        self, density_lattice: float | np.ndarray
    ) -> float | np.ndarray:
        """Lattice density to physical pressure through the lattice EOS."""
        return _scale(np.asarray(density_lattice) * CS2, self.pressure_scale)

    def force(self, lattice: float | np.ndarray) -> float | np.ndarray:
        return _scale(lattice, self.force_scale)

    def to_force(self, physical: float | np.ndarray) -> float | np.ndarray:
        return _scale(physical, 1.0 / self.force_scale)

    def vorticity(self, lattice: float | np.ndarray) -> float | np.ndarray:
        """Lattice vorticity (per step) to inverse seconds."""
        return _scale(lattice, self.vorticity_scale)

    def to_vorticity(self, physical: float | np.ndarray) -> float | np.ndarray:
        return _scale(physical, 1.0 / self.vorticity_scale)

    def density(self, lattice: float | np.ndarray) -> float | np.ndarray:
        return _scale(lattice, self.density_ref)

    def to_density(self, physical: float | np.ndarray) -> float | np.ndarray:
        return _scale(physical, 1.0 / self.density_ref)

    # -- diagnostics -------------------------------------------------------
    def mach(self, u_lattice: float) -> float:
        """Lattice Mach number ``u / cs`` with ``cs = sqrt(cs^2)``."""
        return float(u_lattice) / float(np.sqrt(CS2))

    def summarize(self) -> dict[str, float]:
        """Scale factors and dimensionless diagnostics for the metadata."""
        return {
            "velocity": self.velocity_scale,
            "pressure": self.pressure_scale,
            "force": self.force_scale,
            "vorticity": self.vorticity_scale,
            "density_reference": self.density_ref,
        }


__all__ = ["UnitConverter"]
