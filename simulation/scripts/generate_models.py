#!/usr/bin/env python3
"""Generate the analytic model set used by tests and report smoke tests.

Writes STL files under ``simulation/assets/3d-files``.  These are the only
models the test-suite and report tooling rely on — no third-party meshes are
required.  The output directory is gitignored; run this once on a fresh
clone (``tests/conftest.py`` also does it automatically when assets are
missing).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv

OUT = Path(__file__).resolve().parents[1] / "assets" / "3d-files"


def _save(mesh: pv.PolyData, name: str) -> None:
    mesh = mesh.triangulate().clean()
    path = OUT / name
    mesh.save(path)
    print(f"wrote {path} points={mesh.n_points} faces={mesh.n_cells}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    _save(pv.Sphere(radius=0.5, theta_resolution=120, phi_resolution=120), "sphere.stl")
    _save(
        pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=0.25, height=1.0,
                    resolution=120, capping=True),
        "cylinder.stl",
    )
    _save(
        pv.Cube(center=(0, 0, 0), x_length=1.044, y_length=0.389, z_length=0.288),
        "ahmed_box.stl",
    )

    _save(pv.Cube(x_length=1.2, y_length=0.7, z_length=0.45), "cube.stl")

    ellipsoid = pv.Sphere(radius=0.6, theta_resolution=96, phi_resolution=96)
    ellipsoid.points = ellipsoid.points * np.array([1.0, 0.67, 0.42], dtype=float)
    _save(ellipsoid, "ellipsoid.stl")

    _save(
        pv.Cone(center=(0, 0, 0), direction=(0, 0, 1), height=1.2, radius=0.4,
                resolution=64, capping=True),
        "cone.stl",
    )
    _save(
        pv.Cone(center=(0, 0, 0), direction=(0, 0, 1), height=1.2, radius=0.55,
                resolution=4, capping=True),
        "pyramid.stl",
    )
    _save(
        pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=0.18, height=1.2,
                    resolution=96, capping=True),
        "cylinder_tall.stl",
    )
    _save(
        pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=0.55, height=0.5,
                    resolution=96, capping=True),
        "cylinder_short.stl",
    )
    _save(
        pv.Cylinder(center=(0, 0, 0), direction=(1, 0, 0), radius=0.6, height=0.08,
                    resolution=96, capping=True),
        "plate.stl",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
