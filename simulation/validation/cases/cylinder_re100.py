"""Flow past a 2-D cylinder at Re = 100.

The case is a periodic-in-z cylinder in a uniform stream.  At Re=100 the wake
sheds a von Karman vortex street, so the drag coefficient and Strouhal number
must be measured from the settled shedding window.

Reference values (unconfined cylinder, Re=100):
    Cd ~ 1.33
    St ~ 0.165

    Williamson, C. H. K. (1996). Vortex dynamics in the cylinder wake.
    Annual Review of Fluid Mechanics, 28, 477-539.

This domain has finite blockage (10% by width); tolerances are widened and the
blockage is recorded as uncertainty context rather than hidden.
"""

from __future__ import annotations

import numpy as np

from sstream.fields import strouhal_number
from validation.harness import Quantity

from ._common import work_units

RE = 100.0
DIAMETER = 0.01


class CylinderRe100Case:
    name = "cylinder_re100"
    category = "literature-benchmark"
    reference_source = (
        "Williamson (1996), Annu. Rev. Fluid Mech. 28, 477-539; "
        "unconfined-cylinder Re=100 reference with finite-blockage note"
    )
    tolerance_id = "cylinder_re100"

    def __init__(self, *, device: str | None = None) -> None:
        self.device = device
        self.last_device: str | None = None
        self.last_work_units = 0
        self._quick = False

    def run(self, *, quick: bool = False) -> dict[str, Quantity]:
        from sstream.general import GeneralPlan, run_general
        from sstream.spec import Box, Domain, Fluid, Inlet, Outlet, Periodic, ProceduralSolid

        self._quick = quick

        # Quick mode proves the case runs at Re=100 and produces a sane drag.
        # Full mode resolves shedding well enough for Strouhal extraction.
        cells = 160 if quick else 240
        steps = 20000 if quick else 50000
        length = 0.16
        width = 0.12  # 8.3% blockage
        height = 0.01
        u = 0.1

        domain = Domain(
            shape=Box(length=length, width=width, height=height, cells_streamwise=cells),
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
                    # Slight y offset breaks symmetry so shedding can start.
                    "center": (0.05, 0.002, height * 0.5),
                    "radius": DIAMETER * 0.5,
                    "axis": "z",
                },
            ),
        )
        fluid = Fluid(
            speed=u,
            kinematic_viscosity=u * DIAMETER / RE,
            reference_length=DIAMETER,
            density=1.0,
        )
        plan = GeneralPlan(
            domain=domain,
            fluid=fluid,
            steps=steps,
            u_lattice=0.05,
            smagorinsky=0.0,
            dye=False,
            device=self.device,
        )

        result = run_general(plan)
        self.last_device = result.device
        self.last_work_units = work_units(result.steps, domain.shape.grid_shape)

        # Strouhal number from lift (transverse force), not drag.
        st = strouhal_number(
            result.cl_trace,
            sample_steps=result.sample_steps,
            reference_length_lattice=DIAMETER / domain.shape.cell_size,
            u_lattice=plan.u_lattice,
        )
        blockage = DIAMETER / width
        values = {
            "cd": Quantity(float(result.cd), "1", uncertainty=0.05),
            "blockage": Quantity(blockage, "1"),
            # ``reynolds`` is the setup sanity check (the target Re).  The
            # effective value uses the measured freestream and is reported
            # alongside so a reader can see any drift.
            "reynolds": Quantity(float(result.reynolds_input), "1"),
            "reynolds_effective": Quantity(float(result.reynolds_effective), "1"),
        }
        if st is not None:
            values["strouhal"] = Quantity(st, "1", uncertainty=0.01)
        elif not quick:
            values["strouhal"] = Quantity(float("nan"), "1")
        else:
            # Quick mode: report the absence explicitly via cl amplitude so the
            # case still does real work and checks Re/Cd.
            values["cl_amplitude"] = Quantity(float(result.cl_amplitude), "1")
        return values

    def assertions(self, values, tolerances):
        from validation.harness import make_assertion

        assertions = [
            make_assertion(
                case=self.name,
                quantity="cd",
                value=values["cd"].value,
                reference=1.33,
                tolerance=tolerances["cd"],
                uncertainty=values["cd"].uncertainty,
                provenance={"blockage": values["blockage"].value},
            ),
            make_assertion(
                case=self.name,
                quantity="reynolds",
                value=values["reynolds"].value,
                reference=100.0,
                tolerance=tolerances["reynolds"],
            ),
        ]
        if "strouhal" in values:
            if self._quick:
                # Quick mode is a smoke test: the coarse grid resolves the wake
                # but not the shedding frequency to the benchmark tolerance.
                # Full mode asserts Strouhal; quick mode still asserts Re and Cd.
                return assertions
            assertions.append(
                make_assertion(
                    case=self.name,
                    quantity="strouhal",
                    value=values["strouhal"].value,
                    reference=0.165,
                    tolerance=tolerances["strouhal"],
                    uncertainty=values["strouhal"].uncertainty,
                    provenance={"signal": "lift/cl_trace"},
                )
            )
        return assertions
