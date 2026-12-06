"""Runnable examples must load through the public spec contract."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from sstream.general import GeneralPlan
from sstream.spec import Domain, Fluid

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.cpu
@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.py")), ids=lambda p: p.name)
def test_example_defines_domain_fluid_and_plan(path: Path) -> None:
    module = _load(path)
    assert isinstance(module.domain, Domain)
    assert isinstance(module.fluid, Fluid)
    assert isinstance(module.plan, GeneralPlan)
    assert module.plan.domain is module.domain
    assert module.plan.fluid is module.fluid
