# Validation report

> Generated from `simulation/validation/run_all.py`. Do not hand-edit numbers.
> Source JSON: `/home/Code1/dev/Projects/S-Stream/simulation/validation/results/validation.json` (2026-12-11T17:04:11.608090+00:00).
> Status: **PASS** (8/8 cases passed, 0 failed, 0 errored).

Read this with the category/tier/tolerance in mind:
- `analytic`: checked against an analytic solution (strongest).
- `benchmark`: checked against a literature value or approximate reference (tolerance matters).
- `qualitative`: checks expected behavior only (weakest).

## Provenance

- Package: `sstream-studio 0.1.0`
- Commit: `5d001dcb417d6cc93f797dfdf43b812b54ec3bcd`
- Branch: `beta`
- Warp: `1.20.0` (CUDA toolkit `13.4`)
- Device: `['cpu', 'cuda']`

## Case summary

| Case | Category | Status | Assertions | Work units | Elapsed (s) |
|---|---|---|---:|---:|---:|
| couette | analytic | **PASS** | 2 | 4096000 | 5.12 |
| poiseuille | analytic | **PASS** | 3 | 2048000 | 0.59 |
| taylor_green | analytic | **PASS** | 2 | 819200 | 0.03 |
| cavity_ghia_100 | benchmark | **PASS** | 2 | 1105920000 | 6.32 |
| cylinder_re100 | benchmark | **PASS** | 2 | 3840000000 | 19.46 |
| stokes_sphere | benchmark | **PASS** | 1 | 524288000 | 2.89 |
| tesla_valve | qualitative | **PASS** | 1 | 18432000 | 7.69 |
| porous_kozeny | benchmark | **PASS** | 1 | 884736000 | 6.33 |

## Assertions

| Case | Quantity | Value | Reference | Rel. error | Tolerance | Uncertainty | Tier | Result |
|---|---|---:|---:|---:|---:|---:|:---:|:---:|
| couette | profile_error | 2.106279e-05 | 0.000000 | 0.002% | 0.0% + 0.01 abs | 0 | A | PASS |
| couette | transverse_speed | 3.278091e-06 | 0.000000 | 0.000% | 0.0% + 0.001 abs | 0 | A | PASS |
| poiseuille | profile_error | 0.005660 | 0.000000 | 0.566% | 0.0% + 0.015 abs | 0 | A | PASS |
| poiseuille | force_balance_error | 7.752329e-06 | 0.000000 | 0.001% | 0.0% + 0.01 abs | 0 | A | PASS |
| poiseuille | symmetry_error | 1.862645e-08 | 0.000000 | 0.000% | 0.0% + 1e-06 abs | 0 | A | PASS |
| taylor_green | kinetic_energy_ratio | 0.988216 | 1.000000 | 1.178% | 2.0% | 0 | A | PASS |
| taylor_green | divergence_rms | 2.692451e-06 | 0.000000 | 0.000% | 0.0% + 0.001 abs | 0 | A | PASS |
| cavity_ghia_100 | centerline_u_error | 0.034319 | 0.000000 | 3.432% | 0.0% + 0.05 abs | 0.00907487 | B | PASS |
| cavity_ghia_100 | centerline_v_error | 0.011367 | 0.000000 | 1.137% | 0.0% + 0.05 abs | 0.00626761 | B | PASS |
| cylinder_re100 | cd | 1.388490 | 1.330000 | 4.398% | 20.0% | 0.05 | B | PASS |
| cylinder_re100 | reynolds | 100.000000 | 100.000000 | 0.000% | 2.0% | 0 | A | PASS |
| stokes_sphere | drag_coefficient_error | 0.095552 | 0.000000 | 9.555% | 0.0% + 0.2 abs | 0 | C | PASS |
| tesla_valve | diodicity_error | 0.000000 | 0.000000 | 0.000% | 0.0% + 0.1 abs | 0 | D | PASS |
| porous_kozeny | permeability_ratio_error | -0.039326 | 0.000000 | 3.933% | 0.0% + 0.1 abs | 0 | B | PASS |

## Reproduce

```sh
cd simulation
python -m validation.run_all --md ../VALIDATION.md
```
