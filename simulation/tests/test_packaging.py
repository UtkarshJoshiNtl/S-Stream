"""Packaging metadata must declare every third-party import in the package.

A clean install is part of the Phase 0 exit criteria.  This test parses the
package source instead of trusting the lockfile, and checks that each
third-party top-level import maps to a declared runtime dependency.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PACKAGE_DIR / "sstream"
PYPROJECT = PACKAGE_DIR / "pyproject.toml"


def _normalize(distribution: str) -> str:
    return distribution.lower().replace("_", "-")


def _declared_dependencies() -> set[str]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    declared = set()
    for requirement in data["project"]["dependencies"]:
        name = requirement.split(";")[0]
        for separator in ("<", ">", "=", "!", "~", "["):
            name = name.split(separator)[0]
        declared.add(_normalize(name.strip()))
    return declared


def _third_party_imports() -> set[str]:
    imports: set[str] = set()
    for path in sorted(SRC_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue
                if node.module:
                    imports.add(node.module.split(".")[0])

    local = {"sstream", "validation"}
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    return {name for name in imports if name not in local and name not in stdlib}


def _distribution_for(module: str) -> str | None:
    packages = metadata.packages_distributions()
    distributions = packages.get(module)
    if not distributions:
        return None
    return distributions[0]


@pytest.mark.cpu
def test_every_third_party_import_is_declared() -> None:
    declared = _declared_dependencies()
    missing: list[str] = []

    for module in sorted(_third_party_imports()):
        distribution = _distribution_for(module)
        if distribution is None:
            missing.append(f"{module} (no installed distribution provides it)")
            continue
        if _normalize(distribution) not in declared:
            missing.append(f"{module} -> {distribution}")

    assert missing == [], (
        "pyproject.toml must declare every direct runtime import; missing: "
        + ", ".join(missing)
    )


@pytest.mark.cpu
def test_unused_visualization_dependencies_are_not_declared() -> None:
    declared = _declared_dependencies()
    assert "pyvista" not in declared
    assert "vtk" not in declared
