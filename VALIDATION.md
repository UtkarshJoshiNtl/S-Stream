# Validation report

> Generated from `simulation/validation/run_all.py`. Numbers below come from the recorded JSON run.
> Source JSON: `validation/results/validation.json` (2026-12-08T18:01:00.721296+00:00).
> Status: **PASS** (8/8 cases passed in this run; read category/tier/tolerance).

Read this with the category/tier/tolerance in mind:
- `analytic`: checked against an analytic solution (strongest).
- `benchmark`: checked against a literature value or approximate reference (tolerance matters).
- `qualitative`: checks expected behavior only (weakest).

## Provenance

- Package: `sstream-studio 0.1.0`
- Commit: `3c94137008a6ee4d934f460e2fbfb86405aa1b1a`
- Branch: `beta`
- Warp: `1.20.0` (CUDA toolkit `13.4`)
- Device: `['cpu', 'cuda']`

## Case summary

| Case | Category | Status | Assertions | Work units | Elapsed (s) |
|---|---|---|---:|---:|---:|
| couette | analytic | **PASS** | 2 | 20480000 | 2.78 |
| poiseuille | analytic | **PASS** | 3 | 3840000 | 0.85 |
| taylor_green | analytic | **PASS** | 2 | 8192000 | 0.07 |
| cavity_ghia_100 | benchmark | **PASS** | 2 | 5242880000 | 28.48 |
| cylinder_re100 | benchmark | **PASS** | 3 | 32400000000 | 157.36 |
| stokes_sphere | benchmark | **PASS** | 1 | 15728640000 | 76.49 |
| tesla_valve | qualitative | **PASS** | 1 | 245760000 | 57.64 |
| porous_kozeny | benchmark | **PASS** | 1 | 4423680000 | 29.83 |

## Assertions

| Case | Quantity | Value | Reference | Rel. error | Tolerance | Uncertainty | Tier | Result |
|---|---|---:|---:|---:|---:|---:|:---:|:---:|
| couette | profile_error | 9.793043e-05 | 0.000000 | 0.010% | 0.0% + 0.01 abs | 0 | A | PASS |
| couette | transverse_speed | 5.400021e-06 | 0.000000 | 0.001% | 0.0% + 0.001 abs | 0 | A | PASS |
| poiseuille | profile_error | 0.003763 | 0.000000 | 0.376% | 0.0% + 0.015 abs | 0 | A | PASS |
| poiseuille | force_balance_error | 1.940168e-04 | 0.000000 | 0.019% | 0.0% + 0.01 abs | 0 | A | PASS |
| poiseuille | symmetry_error | 8.195639e-08 | 0.000000 | 0.000% | 0.0% + 1e-06 abs | 0 | A | PASS |
| taylor_green | kinetic_energy_ratio | 0.997385 | 1.000000 | 0.261% | 2.0% | 0 | A | PASS |
| taylor_green | divergence_rms | 5.096153e-07 | 0.000000 | 0.000% | 0.0% + 0.001 abs | 0 | A | PASS |
| cavity_ghia_100 | centerline_u_error | 0.025711 | 0.000000 | 2.571% | 0.0% + 0.05 abs | 0.00703764 | B | PASS |
| cavity_ghia_100 | centerline_v_error | 0.010736 | 0.000000 | 1.074% | 0.0% + 0.05 abs | 0.00572076 | B | PASS |
| cylinder_re100 | cd | 1.566349 | 1.330000 | 17.771% | 20.0% | 0.05 | B | PASS |
| cylinder_re100 | reynolds | 100.000000 | 100.000000 | 0.000% | 2.0% | 0 | A | PASS |
| cylinder_re100 | strouhal | 0.170000 | 0.165000 | 3.030% | 10.0% | 0.01 | B | PASS |
| stokes_sphere | drag_coefficient_error | 0.110383 | 0.000000 | 11.038% | 0.0% + 0.2 abs | 0 | C | PASS |
| tesla_valve | diodicity_error | 0.000000 | 0.000000 | 0.000% | 0.0% + 0.1 abs | 0 | D | PASS |
| porous_kozeny | permeability_ratio_error | -0.039334 | 0.000000 | 3.933% | 0.0% + 0.1 abs | 0 | B | PASS |

## Reproduce

```sh
cd simulation
python -m validation.run_all --md ../VALIDATION.md
```
