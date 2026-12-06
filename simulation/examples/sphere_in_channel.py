"""Minimal runnable spec: low-Re flow past a sphere in a channel.

Run it with:

    python -m sstream.cli simulation/examples/sphere_in_channel.py \
        --out simulation/output/sphere

Keep ``cells_streamwise`` small for a first smoke run.  The numbers here are
a demonstration, not a validated benchmark; see VALIDATION.md for the trust
status of each case.
"""

from sstream.general import GeneralPlan
from sstream.spec import Box, Domain, Fluid, Inlet, Outlet, ProceduralSolid, Wall

diameter = 0.0008
domain = Domain(
    shape=Box(
        length=0.02,
        width=0.004,
        height=0.004,
        cells_streamwise=64,
    ),
    boundaries={
        "xmin": Inlet.into("xmin", 0.05),
        "xmax": Outlet(mode="fixed_density"),
        "ymin": Wall(kind="no_slip"),
        "ymax": Wall(kind="no_slip"),
        "zmin": Wall(kind="no_slip"),
        "zmax": Wall(kind="no_slip"),
    },
    solid=ProceduralSolid(
        "sphere",
        {"center": (0.008, 0.0, 0.002), "radius": diameter * 0.5},
    ),
)

fluid = Fluid(
    speed=0.002,
    kinematic_viscosity=1.0e-6,
    reference_length=diameter,
    density=1000.0,
)

plan = GeneralPlan(
    domain=domain,
    fluid=fluid,
    steps=2000,
    u_lattice=0.05,
    dye=True,
)
