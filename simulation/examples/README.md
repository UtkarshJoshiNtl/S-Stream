# Examples

These files are specs, not scripts.  Pass one to the CLI:

```sh
python -m sstream.cli simulation/examples/sphere_in_channel.py --out simulation/output/sphere
```

- `sphere_in_channel.py` — minimal low-Re sphere case; intended as a smoke
  run and a starting point, not as a validated benchmark.

The examples are loaded by the public `sstream.cli` entry point.  They must
not import private modules or reach into solver internals.
