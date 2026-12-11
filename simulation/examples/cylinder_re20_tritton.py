"""Flow past a cylinder at Re=20 (steady laminar).

Real-life comparison:
    Tritton, D. J. (1959), "Experiments on the flow past a circular cylinder at
    low Reynolds numbers", J. Fluid Mech. 6, 547-567.

At Re=20 the wake is steady (two attached vortices, no shedding). Tritton's
measurements give a drag coefficient around Cd ~ 2.0-2.1 for an unconfined
cylinder. This setup has finite blockage (~8.3%), so Cd may be a bit higher.

Run:
    cd simulation
    .venv/bin/python -m sstream.cli examples/cylinder_re20_tritton.py --out ../output/cylinder_re20

After the run, check `output/cylinder_re20/metadata.json` and
`output/cylinder_re20/force_history.csv` for Cd.
"""

from sstream.general import GeneralPlan
from sstream.spec import Box, Domain, Fluid, Inlet, Outlet, Periodic, ProceduralSolid

diameter = 0.01  # m
u = 0.1          # m/s (used for Re matching)
re = 20.0

domain = Domain(
    shape=Box(
        length=0.16,
        width=0.12,      # blockage = D/W = 8.3%
        height=0.01,     # thin periodic span (2D-like)
        cells_streamwise=160,
    ),
    boundaries={
        "xmin": Inlet.into("xmin", 0.05),
        "xmax": Outlet(mode="fixed_density"),
        "ymin": Periodic(),
        "ymax": Periodic(),
        "zmin": Periodic(),
        "zmax": Periodic(),
    },
    solid=ProceduralSolid(
        "cylinder",
        {
            "center": (0.05, 0.0, 0.005),
            "radius": diameter * 0.5,
            "axis": "z",
        },
    ),
)

fluid = Fluid(
    speed=u,
    kinematic_viscosity=u * diameter / re,
    reference_length=diameter,
    density=1.0,
)

plan = GeneralPlan(
    domain=domain,
    fluid=fluid,
    steps=12000,
    u_lattice=0.05,
    dye=True,
)
