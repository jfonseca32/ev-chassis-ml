"""Compare the reference ladder with the published Fusion simulations."""

from argparse import ArgumentParser
from dataclasses import replace
from functools import partial
from itertools import pairwise
from logging import INFO, basicConfig
from pathlib import Path

from chassis.analysis.metrics import FrameMass
from chassis.models.materials import Material
from chassis.models.model import BeamMember, BeamModel, Node
from chassis.models.sections import RectangularTube
from chassis.results.export import CaseRow, case_rows, write_case_table
from chassis.solvers import solve_linear
from studies._case_metrics import case_responses, torsion_responses
from studies._fixtures import bending_simulation, torsion_simulation

# Figure 10 applies this magnitude at each of the two front load points.
PAPER_FORCE_N = 11_246.0
OUTPUT_PATH = Path("data/generated/paper_comparison/results.csv")
FRONT_AXLE = ("front_left", "front_right")
REAR_AXLE = ("rear_left", "rear_right")
BENDING_REGION_LOADS_N = (
    ("crossmember-0", 5_199.30),
    ("crossmember-2", 10_349.55),
    ("crossmember-4", 3_335.40),
)


def build_paper_model(
    *, material: Material, rail_section: RectangularTube
) -> BeamModel:
    """Build the paper's stepped ladder in FLU.

    Parameters
    ----------
    material : Material
        Material assigned to all members in this case.
    rail_section : RectangularTube
        Rail section from the nominal design or a Table 7 variant.

    Returns
    -------
    BeamModel
        Connected frame with axle nodes, five interior crossmembers,
        and two end members that extend out of the rails.
    """
    # CAD rail centerline and stations for the two axles and five
    # interior crossmembers, in meters from the rear axle
    stations = (
        ("rear_tip", -0.620000, 0.00),
        ("crossmember_0", -0.170000, 0.00),
        ("rear", 0.0, 0.00),
        ("rise", 0.261905, 0.25),
        ("crossmember_1", 0.479955, 0.25),
        ("crossmember_2", 1.179920, 0.25),
        ("crossmember_3", 1.879885, 0.25),
        ("fall", 2.049670, 0.25),
        ("front", 2.450000, -0.10),
        ("crossmember_4", 2.629755, -0.10),
        ("front_tip", 3.360000, -0.10),
    )

    # The rail centerline spacing is the outside width minus one rail width.
    half_spacing = (1.520 - rail_section.width_m) / 2
    clear_span = 1.520 - 2 * rail_section.width_m
    crossmember_section = RectangularTube(
        width_m=0.055, height_m=0.082, thickness_m=0.005
    )

    nodes: list[Node] = []
    members: list[BeamMember] = []
    for side, y_m in (("right", -half_spacing), ("left", half_spacing)):
        rail_nodes = [
            Node(node_id=f"{station}_{side}", position_m=(x_m, y_m, z_m))
            for station, x_m, z_m in stations
        ]
        nodes.extend(rail_nodes)
        members.extend(
            BeamMember(
                member_id=f"{side}-rail-{index}",
                start_node_id=start.node_id,
                end_node_id=end.node_id,
                material=material,
                section=rail_section,
            )
            for index, (start, end) in enumerate(pairwise(rail_nodes))
        )

    members.extend(
        BeamMember(
            member_id=f"crossmember-{index}",
            start_node_id=f"crossmember_{index}_right",
            end_node_id=f"crossmember_{index}_left",
            material=material,
            section=crossmember_section,
        )
        for index in range(5)
    )

    # CAD extrusion is 0.343 m outboard of the right rail. The rear sweep tips are 0.250 m outboard
    for end, x_m, z_m, right_overhang, length_m, section in (
        (
            "rear",
            -0.620,
            0.00,
            0.250,
            clear_span + 0.586,
            replace(rail_section, thickness_m=0.0075),
        ),
        ("front", 3.360, -0.10, 0.343, clear_span + 0.772, rail_section),
    ):
        right_tip = f"{end}_closure_tip_right"
        left_tip = f"{end}_closure_tip_left"
        right_y_m = -half_spacing - right_overhang
        nodes.extend(
            (
                Node(node_id=right_tip, position_m=(x_m, right_y_m, z_m)),
                Node(node_id=left_tip, position_m=(x_m, right_y_m + length_m, z_m)),
            )
        )
        members.extend(
            BeamMember(
                member_id=f"{end}-closure-{part}",
                start_node_id=start,
                end_node_id=finish,
                material=material,
                section=section,
            )
            for part, (start, finish) in zip(
                ("right-overhang", "span", "left-overhang"),
                pairwise((right_tip, f"{end}_tip_right", f"{end}_tip_left", left_tip)),
                strict=True,
            )
        )

    return BeamModel(nodes=tuple(nodes), members=tuple(members))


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
    rail_section = RectangularTube(width_m=0.086, height_m=0.129, thickness_m=0.0076)
    material = Material(
        name="Nominal steel",
        youngs_modulus_pa=200e9,
        poissons_ratio=0.30,
        density_kg_m3=7_850.0,
    )
    model = build_paper_model(material=material, rail_section=rail_section)
    torsion_metrics = partial(
        torsion_responses, front_axle=FRONT_AXLE, rear_axle=REAR_AXLE
    )

    # The bending and torsion cases use different axle restraints
    bending = solve_linear(
        bending_simulation(
            model=model,
            front_axle=FRONT_AXLE,
            rear_axle=REAR_AXLE,
            region_loads_n=BENDING_REGION_LOADS_N,
        )
    )
    torsion = solve_linear(
        torsion_simulation(
            model=model,
            name="paper_torsion",
            front_axle=FRONT_AXLE,
            rear_axle=REAR_AXLE,
            force_per_side_n=PAPER_FORCE_N,
        )
    )

    inputs: CaseRow = {
        "material_name": material.name,
        "youngs_modulus_pa": material.youngs_modulus_pa,
        "rail_width_m": rail_section.width_m,
        "rail_height_m": rail_section.height_m,
        "rail_thickness_m": rail_section.thickness_m,
        "mass_kg": FrameMass(result=bending).calculate(),
    }
    rows = [
        *case_rows(bending, inputs=inputs, metrics=case_responses),
        *case_rows(
            torsion,
            inputs={**inputs, "applied_force_per_side_n": PAPER_FORCE_N},
            metrics=torsion_metrics,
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
            # Recompute G from the variant modulus and the nominal Poisson ratio
            variant_material = replace(
                material,
                name=name,
                youngs_modulus_pa=youngs_modulus_pa,
                shear_modulus_pa=None,
            )

            variant_model = build_paper_model(
                material=variant_material,
                rail_section=RectangularTube(
                    width_m=width_m, height_m=height_m, thickness_m=thickness_m
                ),
            )

            result = solve_linear(
                torsion_simulation(
                    model=variant_model,
                    name="paper_torsion",
                    front_axle=FRONT_AXLE,
                    rear_axle=REAR_AXLE,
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
                    metrics=torsion_metrics,
                )
            )

    write_case_table(rows, args.output)
    print(f"Saved {len(rows)} cases to {args.output}")


if __name__ == "__main__":
    basicConfig(level=INFO, format="%(message)s")
    main()
