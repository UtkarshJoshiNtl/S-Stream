# Validation report

> **Generated file — do not edit by hand.**
> Generated from `validation/results/validation.json` at 2026-12-06T10:49:01.909743+00:00.
> Overall status: **PASS** (4/4 cases passed).

## Provenance

- Package: `sstream-studio 0.1.0`
- Commit: `7632b6635ae26f1e33618f9a703e70590dc29f0c`
- Branch: `trust-first`
- Warp: `1.20.0` (CUDA toolkit `13.4`)
- Device: `cuda`

## Case summary

| Case | Category | Status | Assertions | Work units | Elapsed (s) |
|---|---|---|---:|---:|---:|
| couette | exact-solution | **PASS** | 2 | 20480000 | 2.03 |
| poiseuille | exact-solution | **PASS** | 3 | 3840000 | 0.95 |
| taylor_green | exact-solution | **PASS** | 2 | 8192000 | 0.07 |
| cavity_ghia_100 | literature-benchmark | **PASS** | 2 | 5242880000 | 29.43 |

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

## Reproduce

```sh
cd simulation
python -m validation.run_all
```
