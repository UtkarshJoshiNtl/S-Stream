# Examples

These files are specs, not scripts. Pass one to the CLI:

```sh
cd simulation
.venv/bin/python -m sstream.cli examples/sphere_in_channel.py --out ../output/sphere
```

- `sphere_in_channel.py` — small sphere-in-channel smoke run.
- `cylinder_re20_tritton.py` — cylinder at Re=20 (steady laminar). Includes a real-experiment comparison note (Tritton, 1959) in the file.

The examples are loaded by `sstream.cli`. They should not import private modules or solver internals.
