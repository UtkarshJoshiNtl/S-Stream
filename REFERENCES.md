# References

Notes on references and attribution for S-Stream. No external source code was copied into this project.

## FluidX3D (attribution / license note)

S-Stream's solver was informed by studying ideas from [ProjectPhysX/FluidX3D](https://github.com/ProjectPhysX/FluidX3D) (Dr. Moritz Lehmann): D3Q19 BGK LBM, half-way bounce-back walls, Guo forcing, and GPU-oriented implementation ideas.

FluidX3D is distributed under its own custom license (`LICENSE.md` in that repository). It is not an OSI open-source license and includes restrictions (including no commercial use, no military use, and a restriction on using the source to train AI models). S-Stream does **not** copy or port FluidX3D source code; this note is attribution for ideas/papers.

Relevant FluidX3D papers cited by that project:
- M. Lehmann et al., *Esoteric Pull and Esoteric Push: Two Lattice Boltzmann Algorithms on GPUs*, Computation 10(6):92, 2022. https://doi.org/10.3390/computation10060092
- M. Lehmann, *High Performance Free Surface LBM on GPUs* (and related thesis/papers listed by FluidX3D).

## LBM method references

- Guo, Z., Zheng, C., & Shi, B. (2002). *Discrete lattice effects on the forcing term in the lattice Boltzmann method*. Physical Review E, 65, 046308.
- Zou, Q., & He, X. (1997). *On pressure and velocity boundary conditions for the lattice Boltzmann BGK model*. Physics of Fluids, 9, 1591–1598.

## Validation / comparison references

- White, F. M. *Viscous Fluid Flow* (Couette/Poiseuille analytic profiles).
- Ghia, U., Ghia, K. N., & Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method. *J. Comput. Phys.*, 48, 387–411.
- Williamson, C. H. K. (1996). Vortex dynamics in the cylinder wake. *Annu. Rev. Fluid Mech.*, 28, 477–539.
- Tritton, D. J. (1959). Experiments on the flow past a circular cylinder at low Reynolds numbers. *J. Fluid Mech.*, 6, 547–567.
- Stokes, G. G. (1851). On the effect of the internal friction of fluids on the motion of pendulums. *Trans. Cambridge Phil. Soc.*, 9.
- Happel, J., & Brenner, H. (1983). *Low Reynolds Number Hydrodynamics*.
