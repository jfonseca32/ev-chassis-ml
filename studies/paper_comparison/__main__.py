"""Compare the reference ladder with the published Fusion simulations."""

from argparse import ArgumentParser
from dataclasses import replace
from logging import INFO, basicConfig
from pathlib import Path

from chassis.analysis.metrics import FrameMass
from chassis.models.geometry import build_ladder
from chassis.models.materials import Material
from chassis.models.sections import RectangularTube
from chassis.results.export import CaseRow, case_rows, write_case_table
from chassis.solvers import solve_linear
from studies._case_metrics import case_responses, torsion_responses
from studies._fixtures import bending_simulation, torsion_simulation
from studies.reference_ladder import reference_ladder_geometry

# Figure 10 applies this magnitude at each of the two front load points.
PAPER_FORCE_N = 11_246.0
OUTPUT_PATH = Path("data/generated/paper_comparison/results.csv")


def main() -> None:
    """Build and solve the paper comparison cases, then save selected metrics."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--table-7-variants",
        action="store_true",
        help="Include the two Table 7 steel variants under the paper torsion load.",
    )
    args = parser.parse_args()

    # The nominal comparison uses one geometry and material for both cases
    geometry = reference_ladder_geometry()
    material = Material(
        name="Nominal steel",
        youngs_modulus_pa=200e9,
        poissons_ratio=0.30,
        density_kg_m3=7_850.0,
    )
    model = build_ladder(geometry=geometry, material=material)

    # The bending and torsion cases use different axle restraints
    bending = solve_linear(bending_simulation(model=model))
    torsion = solve_linear(
        torsion_simulation(
            model=model,
            name="paper_torsion",
            force_per_side_n=PAPER_FORCE_N,
        )
    )

    inputs: CaseRow = {
        "material_name": material.name,
        "youngs_modulus_pa": material.youngs_modulus_pa,
        "mass_kg": FrameMass(result=bending).calculate(),
    }
    rows = [
        *case_rows(bending, inputs=inputs, metrics=case_responses),
        *case_rows(
            torsion,
            inputs={**inputs, "applied_force_per_side_n": PAPER_FORCE_N},
            metrics=torsion_responses,
        ),
    ]
    if args.table_7_variants:
        # Table 7 supplies rail dimensions, Young's modulus, and chassis mass
        # for each variant. The other geometry and material inputs stay nominal.
        variants = (
            ("AISI 4130", 0.079, 0.118, 0.0079, 205e9, 344.0),
            ("ASTM A36", 0.091, 0.136, 0.0091, 200e9, 470.0),
        )
        for (
            name,
            width_m,
            height_m,
            thickness_m,
            youngs_modulus_pa,
            published_mass,
        ) in variants:
            variant_geometry = replace(
                geometry,
                rail_section=RectangularTube(
                    width_m=width_m,
                    height_m=height_m,
                    thickness_m=thickness_m,
                ),
            )

            # Recompute G from the variant modulus and the nominal Poisson ratio
            variant_material = replace(
                material,
                name=name,
                youngs_modulus_pa=youngs_modulus_pa,
                shear_modulus_pa=None,
            )

            variant_model = build_ladder(
                geometry=variant_geometry, material=variant_material
            )

            result = solve_linear(
                torsion_simulation(
                    model=variant_model,
                    name="paper_torsion",
                    force_per_side_n=PAPER_FORCE_N,
                )
            )

            rows.extend(
                case_rows(
                    result,
                    inputs={
                        "material_name": name,
                        "youngs_modulus_pa": youngs_modulus_pa,
                        "rail_width_m": width_m,
                        "rail_height_m": height_m,
                        "rail_thickness_m": thickness_m,
                        "mass_kg": FrameMass(result=result).calculate(),
                        "published_mass_kg": published_mass,
                        "applied_force_per_side_n": PAPER_FORCE_N,
                    },
                    metrics=torsion_responses,
                )
            )

    write_case_table(rows, args.output)
    print(f"Saved {len(rows)} cases to {args.output}")


if __name__ == "__main__":
    basicConfig(level=INFO, format="%(message)s")
    main()
