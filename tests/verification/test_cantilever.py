"""Verify a PyNite cantilever model against an analytical beam solution."""

import pytest
from Pynite import FEModel3D

from chassis.materials import REFERENCE_STEEL
from chassis.sections import RectangularTube


def test_cantilever_tip_loads() -> None:
    """Check tip deflection and root reactions for loads along global Y and Z.

    Compare PyNite's deflections with the analytical cantilever solution.
    Check the signed root forces and moments against static equilibrium in the global FLU frame.
    """
    # SI units: m, N, Pa.
    # Hollow rectangular beam. Runs along global X.
    length = 2.0  # Along X
    width = 0.060  # Along Y
    height = 0.100  # Along Z
    thickness = 0.004
    load = -1_000.0

    tube = RectangularTube(width_m=width, height_m=height, thickness_m=thickness)
    section = tube.properties

    model = FEModel3D()
    model.add_node(name="root", X=0, Y=0, Z=0)
    model.add_node(name="tip", X=length, Y=0, Z=0)
    model.add_material(
        name=REFERENCE_STEEL.name,
        E=REFERENCE_STEEL.youngs_modulus_pa,
        G=REFERENCE_STEEL.shear_modulus_pa,
        nu=REFERENCE_STEEL.poissons_ratio,
        rho=REFERENCE_STEEL.density_kg_m3,
    )
    model.add_section(
        name="tube",
        A=section.area_m2,
        Iy=section.iy_m4,
        Iz=section.iz_m4,
        J=section.j_m4,
    )
    model.add_member(
        name="beam",
        i_node="root",
        j_node="tip",
        material_name=REFERENCE_STEEL.name,
        section_name="tube",
    )
    model.def_support(
        node_name="root",
        support_DX=True,
        support_DY=True,
        support_DZ=True,
        support_RX=True,
        support_RY=True,
        support_RZ=True,
    )

    model.add_node_load(node_name="tip", direction="FZ", P=load, case="vertical_load")
    model.add_node_load(node_name="tip", direction="FY", P=load, case="lateral_load")
    model.add_load_combo(name="vertical", factors={"vertical_load": 1.0})
    model.add_load_combo(name="lateral", factors={"lateral_load": 1.0})
    model.analyze_linear()

    root = model.nodes["root"]
    tip = model.nodes["tip"]

    # Independent reference inertias from summing the four wall rectangles
    reference_iy_m4 = 1.6256853333333333e-6
    reference_iz_m4 = 7.220053333333333e-7
    reference_modulus_pa = 200e9
    expected_dz = load * length**3 / (3 * reference_modulus_pa * reference_iy_m4)
    expected_dy = load * length**3 / (3 * reference_modulus_pa * reference_iz_m4)

    assert tip.DZ["vertical"] == pytest.approx(expected_dz, rel=1e-8)
    assert root.RxnFZ["vertical"] == pytest.approx(-load)
    assert root.RxnMY["vertical"] == pytest.approx(load * length)

    assert tip.DY["lateral"] == pytest.approx(expected_dy, rel=1e-8)
    assert root.RxnFY["lateral"] == pytest.approx(-load)
    assert root.RxnMZ["lateral"] == pytest.approx(-load * length)
