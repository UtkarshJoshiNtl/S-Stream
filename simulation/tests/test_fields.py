"""Derived-field tests: curl, reference area, and Cp.

These are pure NumPy checks.  They pin the parts that are easy to get subtly
wrong: axis order in the curl, the choice of silhouette area, and the
lattice equation of state behind Cp.
"""

import numpy as np
import pytest

from sstream import fields
from sstream.lattice import CS2


def test_vorticity_of_solid_body_rotation_is_2_omega():
    nx, ny, nz = 14, 12, 10
    x, y, z = np.indices((nx, ny, nz)).astype(float)
    omega = 2.0
    velocity = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    velocity[..., 0] = -omega * (y * 0.5)
    velocity[..., 1] = omega * (x * 0.5)

    curl = fields.vorticity(velocity, spacing=(0.5, 0.5, 0.5))
    interior = curl[1:-1, 1:-1, 1:-1]
    assert np.allclose(interior[..., 0], 0.0, atol=1e-5)
    assert np.allclose(interior[..., 1], 0.0, atol=1e-5)
    assert np.allclose(interior[..., 2], 2.0 * omega, atol=1e-4)


def test_frontal_area_uses_the_silhouette_not_the_wetted_area():
    solid = np.zeros((4, 3, 2), dtype=bool)
    solid[0:2, 1, 1] = True          # two cells along x, same (y, z) column
    solid[3, 0, 0] = True            # one separate column
    area = fields.frontal_area(solid, spacing=(0.5, 0.25, 0.2))
    assert area == pytest.approx(2 * 0.25 * 0.2)


def test_pressure_coefficient_follows_the_lattice_equation_of_state():
    density = np.array([1.0, 1.01, 0.99], dtype=np.float32)
    cp = fields.pressure_coefficient(density, u_lattice=0.1)
    assert cp[0] == 0.0
    expected = (CS2 * 0.01) / (0.5 * 0.1 * 0.1)
    assert cp[1] == pytest.approx(expected, rel=1e-5)
    assert cp[2] == pytest.approx(-expected, rel=1e-5)


def test_uniform_flow_has_zero_cp_relative_to_measured_probe_density():
    # Analytic uniform-pressure expectation: p-p_ref = 0 everywhere.
    rho_probe = 1.0042
    density = np.full((7, 5, 3), rho_probe, dtype=np.float32)
    cp = fields.pressure_coefficient(
        density, u_lattice=0.06, reference_density=rho_probe
    )
    assert np.allclose(cp, 0.0, atol=1e-7)
