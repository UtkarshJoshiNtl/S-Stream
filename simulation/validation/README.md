# Validation

This folder contains the validation harness and cases for S-Stream.

## What is here

- `cases/` — validation cases (analytic, benchmark, qualitative).
- `tolerances.toml` / `tolerances.lock` — pre-registered tolerances (lock hash protects accidental edits).
- `run_all.py` — runs cases, writes JSON, and renders `VALIDATION.md`.
- `convergence_study.py` — grid-convergence checks.
- `results/` — committed JSON outputs.

## Run

From `simulation/`:

```sh
python -m validation.run_all --list
python -m validation.run_all --quick
python -m validation.run_all --md ../VALIDATION.md
```

`--quick` uses smaller runs for a fast check. Full runs are slower and may need a GPU.

## Reading results

- **analytic**: compared to an analytic solution. Strongest evidence.
- **benchmark**: compared to a literature value or approximate reference. Read the tolerance and notes.
- **qualitative**: checks expected behavior only. Weak evidence.

A case passes only if it does real work, reports quantities, and meets its registered tolerance.
