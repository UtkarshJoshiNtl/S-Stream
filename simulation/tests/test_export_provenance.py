"""The exported manifest carries provenance without a GPU solve."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sstream.export import export_result
from sstream.general import GeneralResult
from sstream.lattice import LatticeUnits
from sstream.spec import Box, Domain, Fluid


@pytest.mark.cpu
@pytest.mark.contract
def test_metadata_contains_provenance(tmp_path: Path) -> None:
    box = Box(length=0.01, width=0.002, height=0.002, cells_streamwise=8)
    domain = Domain(shape=box)
    fluid = Fluid(
        speed=0.001,
        density=1000.0,
        kinematic_viscosity=1.0e-6,
        reference_length=0.001,
    )
    units = LatticeUnits.from_physical(
        speed=fluid.speed,
        kinematic_viscosity=fluid.kinematic_viscosity,
        dx=box.cell_size,
        u_lattice=0.05,
    )
    shape = box.grid_shape
    zeros = np.zeros(shape, dtype=np.float32)
    zeros3 = np.zeros((*shape, 3), dtype=np.float32)

    result = GeneralResult(
        domain=domain,
        fluid=fluid,
        units=units,
        solid=np.zeros(shape, dtype=bool),
        velocity=zeros3,
        vorticity=zeros3,
        dye=zeros,
        density=np.ones(shape, dtype=np.float32),
        pressure=np.zeros(shape, dtype=np.float32),
        cp=np.zeros(shape, dtype=np.float32),
        force=np.array([2.0, -1.0, 0.5]),
        total_force=np.array([4.0, -2.0, 1.0]),
        cd_trace=np.array([0.0]),
        cl_trace=np.array([0.0]),
        sample_steps=[1],
        cd=0.0,
        cl=0.0,
        cl_amplitude=0.0,
        cd_std=0.0,
        cl_std=0.0,
        steps=1,
        elapsed=0.0,
        device="cpu",
    )

    paths = export_result(result, tmp_path)
    assert paths["metadata"].exists()
    # Pressure and Cp are part of the data contract.
    assert paths["pressure"].exists()
    assert paths["cp"].exists()

    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    provenance = metadata["provenance"]
    assert provenance["schema_version"] == 1
    assert provenance["device"] == "cpu"
    assert provenance["config_sha256"]
    assert provenance["package"]["name"] == "sstream-studio"

    # Every exported field states its units, and no field mixes systems.
    field_units = metadata["units"]["fields"]
    assert field_units["velocity"] == "m/s"
    assert field_units["density"] == "kg/m^3"
    assert field_units["pressure"] == "Pa"
    assert field_units["cp"] == "1"
    assert field_units["vorticity"] == "1/s"
    assert field_units["dye"] == "1"
    assert field_units["solid"] == "1"
    assert metadata["units"]["system"] == "SI"

    # Re is reported twice: the input target and the simulated effective value.
    results = metadata["results"]
    assert results["reynolds_input"] == pytest.approx(result.fluid.reynolds)
    assert results["reynolds_effective"] > 0.0
    assert results["mach"] > 0.0
    assert results["tau"] == pytest.approx(result.units.tau)
    # Force vectors are exported in newtons, not raw lattice units.
    from sstream.units import UnitConverter

    converter = UnitConverter.from_units(units, density_ref=fluid.density)
    assert results["force_units"] == "N"
    assert results["force"] == pytest.approx(converter.force(result.force).tolist())
    assert results["total_force"] == pytest.approx(
        converter.force(result.total_force).tolist()
    )
    # Cell-centre bounds are recorded so a consumer can place the array.
    assert "cell_centre_bounds" in metadata["domain"]
    assert "field_ranges" in metadata
