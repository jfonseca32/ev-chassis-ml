import pytest
from Pynite import FEModel3D


def test_cantilever_tip_loads() -> None:
    # SI units: m, N, Pa.
    # Hollow rectangular beam. Runs along global X.
    length = 2.0  # Along X
    youngs_modulus = 200e9
    poisson_ratio = 0.30
    shear_modulus = youngs_modulus / (2 * (1 + poisson_ratio))
    width = 0.060  # Along Y
    height = 0.100  # Along Z
    thickness = 0.004
    load = -1_000.0

    inner_width = width - 2 * thickness
    inner_height = height - 2 * thickness
    area = width * height - inner_width * inner_height
    iy = (width * height**3 - inner_width * inner_height**3) / 12
    iz = (height * width**3 - inner_height * inner_width**3) / 12

    # Thin walled torsion constant, required by PyNite's section API.
    median_width = width - thickness
    median_height = height - thickness
    torsion_constant = (
        2
        * thickness
        * (median_width * median_height) ** 2
        / (median_width + median_height)
    )

    model = FEModel3D()
    model.add_node(name="root", X=0, Y=0, Z=0)
    model.add_node(name="tip", X=length, Y=0, Z=0)
    model.add_material(
        name="steel",
        E=youngs_modulus,
        G=shear_modulus,
        nu=poisson_ratio,
        rho=7_850,
    )
    model.add_section(name="tube", A=area, Iy=iy, Iz=iz, J=torsion_constant)
    model.add_member(
        name="beam",
        i_node="root",
        j_node="tip",
        material_name="steel",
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
    expected_dz = load * length**3 / (3 * youngs_modulus * iy)
    expected_dy = load * length**3 / (3 * youngs_modulus * iz)

    assert tip.DZ["vertical"] == pytest.approx(expected_dz, rel=1e-8)
    assert root.RxnFZ["vertical"] == pytest.approx(-load)
    assert root.RxnMY["vertical"] == pytest.approx(load * length)

    assert tip.DY["lateral"] == pytest.approx(expected_dy, rel=1e-8)
    assert root.RxnFY["lateral"] == pytest.approx(-load)
    assert root.RxnMZ["lateral"] == pytest.approx(-load * length)
