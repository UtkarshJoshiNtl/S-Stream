# Models

No third-party meshes ship in this repository. Every model the tests and
tooling use is generated locally by `scripts/generate_models.py` (the test
suite runs it automatically when assets are missing).

## Generated analytic shapes

| Model | File | Shape |
|---|---|---|
| Sphere | `3d-files/sphere.stl` | UV sphere, radius 0.5 m — validation + default CLI model |
| Cylinder | `3d-files/cylinder.stl` | radius 0.25 m, height 1.0 m |
| Ahmed-style box | `3d-files/ahmed_box.stl` | rectangular prism, reference Ahmed dimensions 1.044 × 0.389 × 0.288 m (not an Ahmed body) |
| Cube | `3d-files/cube.stl` | 1.2 × 0.7 × 0.45 m box |
| Ellipsoid | `3d-files/ellipsoid.stl` | scaled sphere |
| Cone | `3d-files/cone.stl` | height 1.2 m, base radius 0.4 m |
| Pyramid | `3d-files/pyramid.stl` | 4-sided cone |
| Cylinder (tall) | `3d-files/cylinder_tall.stl` | radius 0.18 m, height 1.2 m |
| Cylinder (short) | `3d-files/cylinder_short.stl` | radius 0.55 m, height 0.5 m |
| Plate | `3d-files/plate.stl` | thin disk, radius 0.6 m, thickness 0.08 m |

All are watertight analytic geometry with no licensing concerns. The output
directory `assets/3d-files/` is gitignored.

## Custom models

S-Stream is built for custom models: pass any `.stl`/`.obj`/`.ply` to
`sstream path/to/model.stl` and orient it with the `--orient/--up/--flip/
--yaw/--pitch/--fraction` flags. Nothing in the repo depends on a specific
custom mesh.
