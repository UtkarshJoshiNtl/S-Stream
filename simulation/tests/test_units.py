"""UnitConverter round trips and a dimensional audit.

Every SI <-> lattice conversion lives in one place.  These tests pin the
definitions so a field can never be exported with mixed units:

* length:    ``x_phys = x_lat * dx``
* time:      ``t_phys = t_lat * dt``
* velocity:  ``u_phys = u_lat * dx / dt``
* pressure:  ``p_phys = p_lat * rho_ref * (dx/dt)^2`` (``p_lat = cs^2 rho_lat``)
* force:     ``F_phys = F_lat * rho_ref * dx^4 / dt^2``
* vorticity: ``omega_phys = omega_lat / dt`` (``omega_lat`` per lattice step)
* density:   ``rho_phys = rho_lat * rho_ref``
"""

from __future__ import annotations

import numpy as np
import pytest
from sstream.lattice import CS2, LatticeUnits
from sstream.units import UnitConverter


def _converter(density_ref: float = 1000.0) -> tuple[UnitConverter, LatticeUnits]:
    units = LatticeUnits(dx=1.0e-4, dt=2.0e-6, u_lattice=0.05, tau=0.8)
    return UnitConverter.from_units(units, density_ref=density_ref), units


@pytest.mark.cpu
def test_length_and_time_round_trip() -> None:
    converter, _ = _converter()
    for value in (0.0, 1.0, 7.5, 123.0):
        assert converter.to_length(converter.length(value)) == pytest.approx(value)
        assert converter.to_time(converter.time(value)) == pytest.approx(value)


@pytest.mark.cpu
def test_velocity_round_trip_and_scale() -> None:
    converter, units = _converter()
    assert converter.velocity_scale == pytest.approx(units.dx / units.dt)
    assert converter.velocity(1.0) == pytest.approx(units.dx / units.dt)
    for value in (0.0, 0.02, 0.05):
        assert converter.to_velocity(converter.velocity(value)) == pytest.approx(value)


@pytest.mark.cpu
def test_pressure_round_trip_uses_density_reference_and_velocity_scale() -> None:
    converter, units = _converter(density_ref=998.0)
    speed = units.dx / units.dt
    assert converter.pressure_scale == pytest.approx(998.0 * speed**2)
    for value in (0.0, CS2, 0.5 * 1.0 * 0.05**2):
        assert converter.to_pressure(converter.pressure(value)) == pytest.approx(value)
    # Absolute EOS pressure p = cs^2 rho with rho_lat = 1.
    assert converter.pressure(CS2) == pytest.approx(
        CS2 * 998.0 * (units.dx / units.dt) ** 2
    )


@pytest.mark.cpu
def test_force_round_trip_uses_density_reference() -> None:
    converter, units = _converter(density_ref=998.0)
    assert converter.force_scale == pytest.approx(
        998.0 * units.dx**4 / units.dt**2
    )
    for value in (0.0, 1.0e-6, 3.2e-4):
        assert converter.to_force(converter.force(value)) == pytest.approx(value)


@pytest.mark.cpu
def test_vorticity_round_trip_is_per_time_step() -> None:
    converter, units = _converter()
    assert converter.vorticity_scale == pytest.approx(1.0 / units.dt)
    for value in (0.0, 1.0e-3, 0.25):
        assert converter.to_vorticity(converter.vorticity(value)) == pytest.approx(value)


@pytest.mark.cpu
def test_density_round_trip_uses_density_reference() -> None:
    converter, _ = _converter(density_ref=998.0)
    assert converter.density(1.0) == pytest.approx(998.0)
    for value in (0.99, 1.0, 1.01):
        assert converter.to_density(converter.density(value)) == pytest.approx(value)


@pytest.mark.cpu
def test_mach_and_lattice_quantities_are_reported() -> None:
    converter, units = _converter()
    assert converter.mach(0.05) == pytest.approx(0.05 / np.sqrt(CS2))
    assert converter.tau == pytest.approx(units.tau)
    assert converter.nu_lattice == pytest.approx(units.nu_lattice)
    assert converter.u_lattice == pytest.approx(units.u_lattice)


@pytest.mark.cpu
def test_dimensional_audit_dynamic_pressure_matches_in_si_and_lattice() -> None:
    """One manual audit: q = 0.5 rho u^2 agrees in both unit systems."""
    converter, units = _converter(density_ref=998.0)
    u_lattice = 0.05
    rho_lattice = 1.0
    # Dynamic pressure expressed in lattice units (rho_lat=1).
    q_lattice = 0.5 * rho_lattice * u_lattice**2
    q_physical = converter.pressure(q_lattice)
    # The same number from purely SI quantities.
    u_physical = converter.velocity(u_lattice)
    q_si = 0.5 * converter.density(rho_lattice) * u_physical**2
    assert q_physical == pytest.approx(q_si, rel=1e-12)


@pytest.mark.cpu
def test_dimensional_audit_vorticity_matches_body_rotation() -> None:
    """Vorticity per lattice step converts to 1/s by dividing by dt."""
    converter, units = _converter()
    omega_lattice = 0.01  # radians per lattice step
    omega_physical = converter.vorticity(omega_lattice)
    assert omega_physical == pytest.approx(omega_lattice / units.dt)


@pytest.mark.cpu
def test_array_conversions_preserve_shape_and_scale() -> None:
    converter, _ = _converter()
    values = np.array([0.0, 0.05, 0.1], dtype=np.float32)
    physical = converter.velocity(values)
    assert physical.shape == values.shape
    assert np.allclose(converter.to_velocity(physical), values, rtol=1e-6)


@pytest.mark.cpu
def test_reynolds_effective_tracks_the_measured_freestream() -> None:
    """Re_input is the target; Re_effective uses the probe speed."""
    from sstream.general import GeneralResult
    from sstream.spec import Box, Domain, Fluid

    converter, units = _converter()
    box = Box(length=0.01, width=0.002, height=0.002, cells_streamwise=8)
    fluid = Fluid(
        speed=0.001,
        density=1000.0,
        kinematic_viscosity=1.0e-6,
        reference_length=0.001,
    )
    shape = box.grid_shape
    zeros = np.zeros(shape, dtype=np.float32)
    zeros3 = np.zeros((*shape, 3), dtype=np.float32)

    def make_result(freestream: float) -> GeneralResult:
        return GeneralResult(
            domain=Domain(shape=box),
            fluid=fluid,
            units=units,
            solid=np.zeros(shape, dtype=bool),
            velocity=zeros3,
            vorticity=zeros3,
            dye=zeros,
            density=zeros,
            pressure=zeros,
            cp=zeros,
            force=np.zeros(3),
            total_force=np.zeros(3),
            cd_trace=np.array([]),
            cl_trace=np.array([]),
            sample_steps=[],
            cd=0.0,
            cl=0.0,
            cl_amplitude=0.0,
            cd_std=0.0,
            cl_std=0.0,
            steps=1,
            elapsed=0.0,
            device="cpu",
            freestream_lattice=freestream,
        )

    nominal = make_result(units.u_lattice)
    measured = make_result(units.u_lattice * 0.98)
    expected_effective = (
        units.u_lattice * (fluid.reference_length / units.dx) / units.nu_lattice
    )
    assert nominal.reynolds_input == pytest.approx(fluid.reynolds)
    assert nominal.reynolds_effective == pytest.approx(expected_effective)
    # 2% lower freestream -> 2% lower effective Re, while the target is unchanged.
    assert measured.reynolds_effective == pytest.approx(0.98 * expected_effective)
    assert measured.reynolds_input == pytest.approx(fluid.reynolds)
    assert converter.mach(units.u_lattice) == pytest.approx(0.05 / np.sqrt(CS2))
