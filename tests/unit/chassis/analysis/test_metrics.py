"""Check analytical recovery of beam response metrics."""

from dataclasses import replace
from math import hypot

import pytest

from chassis import (
    BeamMember,
    BeamModel,
    BeamSection,
    CircularTube,
    Node,
    RectangularTube,
)
from chassis.analysis.metrics import (
    FrameMass,
    NominalStress,
    PeakVerticalDeflection,
    RelativeTwist,
)
from chassis.models.geometry import build_ladder
from chassis.models.loads import LoadCase
from chassis.models.simulation import Simulation
from chassis.results import CaseResult, LinearResult, MemberSample, NodeResult
from studies.ev_ladder_frame_bending_torsion import (
    FRONT_AXLE,
    REAR_AXLE,
    reference_ladder_geometry,
)
from tests._materials import TEST_STEEL


def _two_member_model(*, section: BeamSection) -> BeamModel:
    """Build unequal span lengths and mixed strengths for response tests.

    Parameters
    ----------
    section : BeamSection
        Shared section for the two members.

    Returns
    -------
    BeamModel
        Three collinear nodes joined by two members.
    """
    material = replace(TEST_STEEL, yield_strength_pa=250e6)
    weaker = replace(TEST_STEEL, density_kg_m3=7_500, yield_strength_pa=100e6)
    return BeamModel(
        nodes=tuple(
            Node(node_id=node_id, position_m=(x_m, 0, 0))
            for node_id, x_m in (("a", 0.0), ("b", 1.0), ("c", 3.0))
        ),
        members=(
            BeamMember(
                member_id="ab",
                start_node_id="a",
                end_node_id="b",
                section=section,
                material=material,
            ),
            BeamMember(
                member_id="bc",
                start_node_id="b",
                end_node_id="c",
                section=section,
                material=weaker,
            ),
        ),
    )


def test_frame_mass_uses_each_members_length_and_density() -> None:
    """Sum the masses of unequal lengths and densities."""
    section = RectangularTube(width_m=0.060, height_m=0.100, thickness_m=0.004)
    model = _two_member_model(section=section)
    result = LinearResult(
        simulation=Simulation(model=model, supports=(), cases=(LoadCase(name="mass"),)),
        cases={},
        solver_version="fixture",
        elapsed_s=0.0,
    )
    assert FrameMass(result=result).calculate() == pytest.approx(
        (7_850 * 1.0 + 7_500 * 2.0) * 0.001216
    )


def test_peak_vertical_deflection_keeps_the_sign_and_node() -> None:
    """Select by absolute Z translation and retain its sign and ID."""
    zero = (0.0, 0.0, 0.0)
    section = RectangularTube(width_m=0.060, height_m=0.100, thickness_m=0.004)
    result = CaseResult(
        model=_two_member_model(section=section),
        load_case=LoadCase(name="vertical"),
        nodes={
            node_id: NodeResult(
                displacement_m=displacement,
                rotation_rad=zero,
                reaction_force_n=zero,
                reaction_moment_nm=zero,
            )
            for node_id, displacement in (
                ("a", (0.0, 0.0, -0.004)),
                ("b", (0.02, 0.0, 0.003)),
            )
        },
        members={},
    )

    assert PeakVerticalDeflection(result=result).calculate() == ("a", -0.004)


class TestNominalStress:
    """Check section-specific stress and member-specific yield recovery."""

    def test_rectangular_stress_combines_contributions_at_one_sample(self) -> None:
        """Check axial, biaxial bending and thin-wall torsion analytically."""
        section = RectangularTube(width_m=0.060, height_m=0.100, thickness_m=0.004)
        model = _two_member_model(section=section)
        sample = MemberSample(
            distance_from_start_m=0.5,
            force_n=(-12_000, 100, 200),
            moment_nm=(300, -20, 40),
        )
        zero = MemberSample(
            distance_from_start_m=0, force_n=(0, 0, 0), moment_nm=(0, 0, 0)
        )
        result = CaseResult(
            model=model,
            load_case=LoadCase(name="rectangular"),
            nodes={},
            members={"ab": (zero, sample), "bc": (zero,)},
        )
        response = NominalStress(result=result).calculate()
        expected_normal = 12_000 / 0.001216 + 20 * 0.050 / 1.6256853333333333e-6
        expected_normal += 40 * 0.030 / 7.220053333333333e-7
        expected_shear = 300 / (2 * 0.056 * 0.096 * 0.004)

        assert response.peak.member_id == "ab"
        assert response.peak.distance_from_start_m == 0.5
        assert response.peak.normal_pa == pytest.approx(expected_normal)
        assert response.peak.torsional_shear_pa == pytest.approx(expected_shear)
        assert response.peak.equivalent_pa == pytest.approx(
            hypot(expected_normal, 3**0.5 * expected_shear)
        )

    def test_circular_bending_uses_the_resultant_moment(self) -> None:
        """Recover outer-fiber bending and torsional stress from an annulus."""
        section = CircularTube(outer_diameter_m=0.060, thickness_m=0.004)
        sample = MemberSample(
            distance_from_start_m=0, force_n=(0, 0, 0), moment_nm=(-200, 30, -40)
        )
        result = CaseResult(
            model=_two_member_model(section=section),
            load_case=LoadCase(name="circular"),
            nodes={},
            members={"ab": (sample,), "bc": (sample,)},
        )
        response = NominalStress(result=result).calculate()

        assert response.peak.normal_pa == pytest.approx(
            50 * 0.030 / section.properties.iy_m4
        )
        assert response.peak.torsional_shear_pa == pytest.approx(
            200 * 0.030 / section.properties.j_m4
        )

    def test_weaker_member_can_govern_yield_at_lower_stress(self) -> None:
        """Find the lowest strength-to-stress ratio rather than the peak stress."""
        section = RectangularTube(width_m=0.060, height_m=0.100, thickness_m=0.004)
        model = _two_member_model(section=section)
        result = CaseResult(
            model=model,
            load_case=LoadCase(name="mixed"),
            nodes={},
            members={
                key: (
                    MemberSample(
                        distance_from_start_m=0,
                        force_n=(load_n, 0, 0),
                        moment_nm=(0, 0, 0),
                    ),
                )
                for key, load_n in (("ab", 12_000), ("bc", 8_000))
            },
        )
        response = NominalStress(result=result).calculate()

        assert response.peak.member_id == "ab"
        governing = response.governing_yield
        assert governing is not None
        assert governing.member_id == "bc"
        assert governing.yield_safety_factor == pytest.approx(
            100e6 / (8_000 / section.properties.area_m2)
        )

        unknown = replace(model.members[1], material=TEST_STEEL)
        model_with_unknown = replace(model, members=(model.members[0], unknown))
        assert (
            NominalStress(result=replace(result, model=model_with_unknown))
            .calculate()
            .governing_yield
            is None
        )


def test_relative_twist_subtracts_rear_roll() -> None:
    """Remove uniform heave and rear fixture rotation from front roll."""
    geometry = reference_ladder_geometry()
    model = build_ladder(geometry=geometry, material=TEST_STEEL)
    half_span = geometry.centerline_spacing_m / 2
    offsets = {
        "front_left": 0.004 + 0.010 * half_span,
        "front_right": 0.004 - 0.010 * half_span,
        "rear_left": 0.002 + 0.003 * half_span,
        "rear_right": 0.002 - 0.003 * half_span,
    }
    zero = (0.0, 0.0, 0.0)
    result = CaseResult(
        model=model,
        load_case=LoadCase(name="twist"),
        nodes={
            node_id: NodeResult(
                displacement_m=(0.0, 0.0, dz_m),
                rotation_rad=zero,
                reaction_force_n=zero,
                reaction_moment_nm=zero,
            )
            for node_id, dz_m in offsets.items()
        },
        members={},
    )

    assert RelativeTwist(
        result=result, front_nodes=FRONT_AXLE, rear_nodes=REAR_AXLE
    ).calculate() == pytest.approx(0.007)
