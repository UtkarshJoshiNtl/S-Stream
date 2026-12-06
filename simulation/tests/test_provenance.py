"""Provenance is stable, serializable, and sensitive to the config."""

from __future__ import annotations

import json
import re

import pytest
from sstream.provenance import (
    PROVENANCE_SCHEMA_VERSION,
    build_provenance,
    config_sha256,
)

REQUIRED_KEYS = {
    "schema_version",
    "package",
    "git",
    "python",
    "platform",
    "warp",
    "device",
    "seed",
    "config_sha256",
    "created_utc",
}


@pytest.mark.cpu
def test_provenance_has_the_stable_fields() -> None:
    provenance = build_provenance(config={"steps": 10, "u_lattice": 0.05})

    assert REQUIRED_KEYS <= provenance.keys()
    assert provenance["schema_version"] == PROVENANCE_SCHEMA_VERSION
    assert provenance["config_sha256"] == config_sha256(
        {"u_lattice": 0.05, "steps": 10}
    )


@pytest.mark.cpu
def test_provenance_is_json_serializable() -> None:
    provenance = build_provenance(config={"steps": 10})
    encoded = json.dumps(provenance, sort_keys=True)
    assert json.loads(encoded) == provenance


@pytest.mark.cpu
def test_config_hash_is_order_independent_but_content_sensitive() -> None:
    assert config_sha256({"a": 1, "b": 2}) == config_sha256({"b": 2, "a": 1})
    assert config_sha256({"a": 1, "b": 2}) != config_sha256({"a": 1, "b": 3})


@pytest.mark.cpu
def test_config_hash_covers_nested_values() -> None:
    first = config_sha256({"domain": {"grid_shape": (32, 16, 16)}})
    second = config_sha256({"domain": {"grid_shape": (32, 16, 17)}})
    assert first != second


@pytest.mark.cpu
def test_git_commit_is_a_full_sha_or_absent() -> None:
    git = build_provenance()["git"]
    commit = git["commit"]
    assert commit is None or re.fullmatch(r"[0-9a-f]{40}", commit)


@pytest.mark.cpu
def test_missing_config_still_hashes() -> None:
    provenance = build_provenance()
    assert isinstance(provenance["config_sha256"], str)
    assert len(provenance["config_sha256"]) == 64
