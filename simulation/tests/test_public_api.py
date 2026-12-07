"""The supported public surface is importable and the deleted modules stay gone.

Phase 0 freezes the mid-migration package surface.  These tests are the
contract: a clean install must expose exactly the supported modules, and
references to removed modules must fail loudly instead of lingering as
half-working imports.
"""

from __future__ import annotations

import importlib

import pytest

SUPPORTED_MODULES = (
    "sstream.spec",
    "sstream.lattice",
    "sstream.lbm",
    "sstream.run",
    "sstream.general",
    "sstream.flowframe",
    "sstream.units",
    "sstream.export",
    "sstream.cli",
)

DELETED_MODULES = (
    "sstream.mesh",
    "sstream.voxelize",
    "sstream.report",
    "sstream.reporting",
    "sstream.preview",
    "sstream.pipeline",
    "sstream.place",
    "sstream.quality",
    "sstream.schema",
    "sstream.snapshots",
    "sstream.options",
    "sstream.validation",
)

PUBLIC_NAMES = (
    "Box",
    "Periodic",
    "Wall",
    "Inlet",
    "Outlet",
    "Boundary",
    "BodyForce",
    "Driver",
    "ProceduralSolid",
    "MaskSolid",
    "Solid",
    "Fluid",
    "Domain",
    "domain_to_lbm_config",
    "solid_mask",
    "RunResult",
    "run",
    "channel",
    "cavity",
    "porous",
    "GeneralPlan",
    "GeneralResult",
    "run_general",
    "FlowFrame",
    "UnitConverter",
    "export_result",
    "export_domain",
)


@pytest.mark.cpu
@pytest.mark.parametrize("module_name", SUPPORTED_MODULES)
def test_supported_modules_import(module_name: str) -> None:
    importlib.import_module(module_name)


@pytest.mark.cpu
@pytest.mark.parametrize("module_name", DELETED_MODULES)
def test_deleted_modules_are_gone(module_name: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)


@pytest.mark.cpu
def test_package_exports_the_supported_names() -> None:
    import sstream

    missing = [name for name in PUBLIC_NAMES if not hasattr(sstream, name)]
    assert missing == [], f"package is missing public names: {missing}"


@pytest.mark.cpu
def test_all_matches_exported_names() -> None:
    import sstream

    assert set(sstream.__all__) == set(PUBLIC_NAMES)
