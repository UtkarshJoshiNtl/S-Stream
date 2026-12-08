# Grid convergence: manufactured_taylor_green

Quantity: `relative_l2_velocity_error` (relative L2 error against the exact solution).

| resolution | grid | L2 error |
| ---: | :---: | ---: |
| 16 | 16x16 | 9.5189e-03 |
| 32 | 32x32 | 2.3082e-03 |
| 64 | 64x64 | 5.3666e-04 |

- Refinement ratio: **2.000**
- Observed order of accuracy: **2.025**
- Richardson-extrapolated error: **-4.0290e-05**
- GCI (safety factor 1.25): **7.2119e-04** absolute band on the finest-grid error (1.344 relative to that error).

The error extrapolates to zero, so its *relative* GCI is large while the absolute band is the meaningful uncertainty: the finest error is indistinguishable from zero within the band, as a converged scheme requires.
