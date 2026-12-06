"""Provenance metadata for reproducible runs.

Every exported result carries enough information to answer: *what produced
this number?*  The fields are deliberately boring and stable so downstream
tooling can rely on them:

* package name and version,
* git commit/branch/dirty state (when running from a checkout),
* Python, platform, Warp, CUDA and device versions,
* a canonical hash of the run configuration,
* the random seed, if the run uses one,
* a UTC creation timestamp.

The config hash is computed over a canonical JSON rendering, so key order
does not change it but any value does.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

PROVENANCE_SCHEMA_VERSION = 1
PACKAGE_NAME = "sstream-studio"


def canonical_json(value: Any) -> str:
    """Canonical JSON rendering used for hashing."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def config_sha256(config: Any) -> str:
    """SHA-256 of the canonical JSON rendering of ``config``."""
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def _package_version() -> str | None:
    try:
        return metadata.version(PACKAGE_NAME)
    except metadata.PackageNotFoundError:
        return None


def _repo_root() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    return None


def _git_output(repo: Path | None, *args: str) -> str | None:
    if repo is None:
        return None
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip()
    return output or None


def _git_provenance() -> dict[str, Any]:
    repo = _repo_root()
    return {
        "commit": _git_output(repo, "rev-parse", "HEAD"),
        "branch": _git_output(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git_output(repo, "status", "--porcelain")),
    }


def _warp_provenance() -> dict[str, Any]:
    try:
        import warp as wp
    except Exception:
        return {
            "version": None,
            "cuda_toolkit": None,
            "cuda_driver": None,
            "cuda_available": False,
            "cuda_device_count": 0,
        }

    # Warp prints an initialization banner the first time the CUDA version
    # helpers are called.  Provenance must not pollute stdout.
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            toolkit = wp.get_cuda_toolkit_version()
        except Exception:
            toolkit = None
        try:
            driver = wp.get_cuda_driver_version()
        except Exception:
            driver = None
        try:
            available = bool(wp.is_cuda_available())
            count = int(wp.get_cuda_device_count())
        except Exception:
            available = False
            count = 0

    return {
        "version": getattr(wp, "__version__", None),
        "cuda_toolkit": ".".join(str(part) for part in toolkit) if toolkit else None,
        "cuda_driver": ".".join(str(part) for part in driver) if driver else None,
        "cuda_available": available,
        "cuda_device_count": count,
    }


def build_provenance(
    *,
    config: Any = None,
    seed: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable provenance record.

    ``config`` is hashed, not embedded, so large field descriptions do not
    bloat every manifest.  Callers that need the full config should export it
    alongside the provenance record.
    """
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "package": {
            "name": PACKAGE_NAME,
            "version": _package_version(),
        },
        "git": _git_provenance(),
        "python": {
            "version": sys.version.split()[0],
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "warp": _warp_provenance(),
        "device": device,
        "seed": seed,
        "config_sha256": config_sha256(config),
        "created_utc": datetime.now(UTC).isoformat(),
    }


__all__ = [
    "PROVENANCE_SCHEMA_VERSION",
    "build_provenance",
    "canonical_json",
    "config_sha256",
]
