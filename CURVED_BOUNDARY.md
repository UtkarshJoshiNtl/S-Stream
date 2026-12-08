# Curved-boundary (staircase) error

Body diameter = 50% of the domain; errors averaged over 64 sub-cell offsets.

## Sphere: relative volume error

| resolution | error | local position bound (cells) |
| ---: | ---: | ---: |
| 16 | 1.1180e-02 | 0.0541 |
| 32 | 2.5080e-03 | 0.0271 |
| 64 | 7.6354e-04 | 0.0135 |
| 128 | 1.9586e-04 | 0.0068 |

## Cylinder: relative cross-section area error

| resolution | error | local position bound (cells) |
| ---: | ---: | ---: |
| 16 | 2.2274e-02 | 0.0541 |
| 32 | 6.9831e-03 | 0.0271 |
| 64 | 2.5351e-03 | 0.0135 |
| 128 | 9.1807e-04 | 0.0068 |

- Sphere observed order (finest triplet): **1.620**
- Cylinder observed order (finest triplet): **1.460**
- Refinement ratio: **2.000**

Integrated volume/area errors can decay faster than first order because the voxel errors cancel over the surface.  The **local boundary position** cannot: the true surface lies within `sqrt(3)/(2n)` cells of the staircase, so curved-geometry forces are first-order and resolution-dependent.  They are reported as **Tier C** and should not be used as quantitative design numbers; the validity envelope requires at least 10 cells across the body.
