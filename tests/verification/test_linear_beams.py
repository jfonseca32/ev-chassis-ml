"""Verify the adapter with independent elastic beam solutions."""

from dataclasses import replace
from itertools import pairwise
from math import cos, pi, sin

import pytest

from chassis import (
    BeamMember,
    BeamModel,
    BeamSection,
    CircularTube,
    Node,
    RectangularTube,
)
from chassis.models.loads import (
    FIXED_DOFS,
    LoadCase,
    MemberLineLoad,
    MemberPointLoad,
    NodalLoad,
    Support,
)
from chassis.models.model import Vector3
from chassis.models.simulation import Simulation
from chassis.solvers import UnstableModelError, solve_linear

_LENGTH_M = 2.0
_E_PA = 200e9
_TUBE = RectangularTube(width_m=0.060, height_m=0.100, thickness_m=0.004)
_IY_M4 = 1.6256853333333333e-6
_IZ_M4 = 7.220053333333333e-7
from tests._materials import TEST_STEEL


def _beam(
    *,
    section: BeamSection = _TUBE,
    split: bool = False,
    z_reference: Vector3 = (0.0, 0.0, 1.0),
) -> BeamModel:
    """Build a straight beam using one member or two equal members.

    Parameters
    ----------
    section : BeamSection, optional
        Section used for every member.
    split : bool, optional
        Insert a node at midspan when true.
    z_reference : tuple of float, optional
        Global direction of the section's local z for this beam.

    Returns
    -------
    BeamModel
        Straight beam along global +X with nodes named start and end.
    """
    locations = [("start", 0.0)]
    if split:
        locations.append(("middle", _LENGTH_M / 2))
    locations.append(("end", _LENGTH_M))
    return BeamModel(
        nodes=tuple(
            Node(node_id=name, position_m=(x, 0.0, 0.0)) for name, x in locations
        ),
        members=tuple(
            BeamMember(
                member_id=start,
                start_node_id=start,
                end_node_id=end,
                material=TEST_STEEL,
                section=section,
                local_z_reference=z_reference,
            )
            for (start, _), (end, _) in pairwise(locations)
        ),
    )


def test_axial_extension_and_reaction() -> None:
    """Check extension against FL/EA and the signed axial reaction."""
    force_n = 2_000.0
    result = solve_linear(
        Simulation(
            model=_beam(),
            supports=(Support(node_id="start", restrained=FIXED_DOFS),),
            cases=(
                LoadCase(
                    name="axial",
                    loads=(NodalLoad(node_id="end", force_n=(force_n, 0, 0)),),
                ),
            ),
        ),
    ).cases["axial"]
    expected_m = force_n * _LENGTH_M / (_E_PA * 0.001216)
    assert result.nodes["end"].displacement_m == pytest.approx(
        (expected_m, 0, 0), abs=1e-12
    )
    assert result.nodes["start"].reaction_force_n == pytest.approx(
        (-force_n, 0, 0), abs=1e-8
    )


def test_rotated_section_changes_the_bending_axis() -> None:
    """Check a 90 degree roll swaps strong and weak bending response."""
    simulation = Simulation(
        model=_beam(),
        supports=(Support(node_id="start", restrained=FIXED_DOFS),),
        cases=(
            LoadCase(
                name="vertical",
                loads=(NodalLoad(node_id="end", force_n=(0, 0, -1_000)),),
            ),
        ),
    )
    for axis, inertia in (((0.0, 0.0, 1.0), _IY_M4), ((0.0, -1.0, 0.0), _IZ_M4)):
        result = solve_linear(replace(simulation, model=_beam(z_reference=axis))).cases[
            "vertical"
        ]
        deflection = -1_000 * _LENGTH_M**3 / (3 * _E_PA * inertia)
        assert result.nodes["end"].displacement_m == pytest.approx(
            (0, 0, deflection), abs=1e-12
        )
        assert result.nodes["start"].reaction_moment_nm == pytest.approx(
            (0, -2_000, 0), abs=1e-8
        )

    # The lateral movement at an oblique roll checks the rotation sign.
    theta = pi / 6
    axis = (0.0, -sin(theta), cos(theta))
    oblique = solve_linear(replace(simulation, model=_beam(z_reference=axis))).cases[
        "vertical"
    ]
    scale = -1_000 * _LENGTH_M**3 / (3 * _E_PA)
    expected_y = scale * sin(theta) * cos(theta) * (1 / _IZ_M4 - 1 / _IY_M4)
    expected_z = scale * (sin(theta) ** 2 / _IZ_M4 + cos(theta) ** 2 / _IY_M4)
    assert oblique.nodes["end"].displacement_m == pytest.approx(
        (0, expected_y, expected_z), abs=1e-12
    )


def test_circular_tube_torsion() -> None:
    """Check tip twist against TL/GJ and the signed reaction torque."""
    tube = CircularTube(outer_diameter_m=0.060, thickness_m=0.004)
    torque_nm = 400.0
    result = solve_linear(
        Simulation(
            model=_beam(section=tube),
            supports=(Support(node_id="start", restrained=FIXED_DOFS),),
            cases=(
                LoadCase(
                    name="torsion",
                    loads=(NodalLoad(node_id="end", moment_nm=(torque_nm, 0, 0)),),
                ),
            ),
        ),
    ).cases["torsion"]
    j_m4 = pi / 2 * (0.030**4 - 0.026**4)
    g_pa = _E_PA / 2.6
    assert result.nodes["end"].rotation_rad == pytest.approx(
        (torque_nm * _LENGTH_M / (g_pa * j_m4), 0, 0), abs=1e-12
    )
    assert result.nodes["start"].reaction_moment_nm == pytest.approx(
        (-torque_nm, 0, 0), abs=1e-8
    )


def test_simply_supported_bending_and_sample_resolution() -> None:
    """Check midspan deflection and peak moment with coarse and fine samples."""
    force_n = 1_000.0
    simulation = Simulation(
        model=_beam(),
        supports=(
            Support(node_id="start", restrained=("DX", "DY", "DZ", "RX")),
            Support(node_id="end", restrained=("DY", "DZ")),
        ),
        cases=(
            LoadCase(
                name="midspan",
                loads=(NodalLoad(node_id="middle", force_n=(0, 0, -force_n)),),
            ),
        ),
    )
    model = _beam(split=True)
    expected_m = -force_n * _LENGTH_M**3 / (48 * _E_PA * _IY_M4)
    for count in (2, 17):
        result = solve_linear(
            replace(simulation, model=model, force_samples_per_member=count)
        ).cases["midspan"]
        assert result.nodes["middle"].displacement_m[2] == pytest.approx(expected_m)
        assert result.nodes["start"].reaction_force_n[2] == pytest.approx(force_n / 2)
        assert result.nodes["end"].reaction_force_n[2] == pytest.approx(force_n / 2)
        assert len(result.members["start"]) == count
        peak_moment = max(
            abs(sample.moment_nm[1])
            for samples in result.members.values()
            for sample in samples
        )
        assert peak_moment == pytest.approx(force_n * _LENGTH_M / 4)


def test_member_loads_and_self_weight_equilibrium() -> None:
    """Check signed reaction equilibrium for member loads and gravity."""
    simulation = Simulation(
        model=_beam(),
        supports=(Support(node_id="start", restrained=FIXED_DOFS),),
        cases=(
            LoadCase(name="gravity_only", gravity_m_s2=9.81),
            LoadCase(
                name="service",
                gravity_m_s2=9.81,
                loads=(
                    MemberPointLoad(
                        member_id="start",
                        distance_from_start_m=0.37,
                        force_n=(0, 0, -400),
                    ),
                    MemberLineLoad(
                        member_id="start",
                        start_m=0.5,
                        end_m=1.5,
                        start_force_n_per_m=(0, 0, 0),
                        end_force_n_per_m=(0, 0, -1_200),
                    ),
                ),
            ),
        ),
    )
    solved = solve_linear(replace(simulation, force_samples_per_member=2))
    result = solved.cases["service"]
    weight_n = 7_850 * 0.001216 * _LENGTH_M * 9.81
    resultant_n = weight_n + 400 + 600
    moment_nm = weight_n * (_LENGTH_M / 2) + 400 * 0.37 + 600 * (0.5 + 2 / 3)

    # The other case is independent: it sees neither the service loads nor
    # their extra sample positions.
    gravity_only = solved.cases["gravity_only"]
    assert gravity_only.nodes["start"].reaction_force_n == pytest.approx(
        (0, 0, weight_n), abs=1e-8
    )
    assert gravity_only.nodes["start"].reaction_moment_nm == pytest.approx(
        (0, -weight_n * (_LENGTH_M / 2), 0), abs=1e-8
    )
    assert tuple(
        sample.distance_from_start_m for sample in gravity_only.members["start"]
    ) == (
        0.0,
        2.0,
    )

    assert result.nodes["start"].reaction_force_n == pytest.approx(
        (0, 0, resultant_n), abs=1e-8
    )
    assert result.nodes["start"].reaction_moment_nm == pytest.approx(
        (0, -moment_nm, 0), abs=1e-8
    )
    assert tuple(
        sample.distance_from_start_m for sample in result.members["start"]
    ) == (
        0.0,
        0.37,
        0.5,
        1.5,
        2.0,
    )


def test_rejects_unrestrained_rigid_body_modes() -> None:
    """Classify a free beam as unstable instead of returning invalid results."""
    with pytest.raises(UnstableModelError):
        solve_linear(
            Simulation(
                model=_beam(),
                supports=(),
                cases=(
                    LoadCase(
                        name="free",
                        loads=(NodalLoad(node_id="end", force_n=(0, 0, -100)),),
                    ),
                ),
            ),
        )


def test_refining_samples_captures_the_distributed_load_peak() -> None:
    """Recover the analytical interior moment when sampling includes midspan."""
    intensity_n_per_m = 600.0
    model = _beam()
    simulation = Simulation(
        model=_beam(),
        supports=(
            Support(node_id="start", restrained=("DX", "DY", "DZ", "RX")),
            Support(node_id="end", restrained=("DY", "DZ")),
        ),
        cases=(
            LoadCase(
                name="distributed",
                loads=(
                    MemberLineLoad(
                        member_id="start",
                        start_force_n_per_m=(0, 0, -intensity_n_per_m),
                        end_force_n_per_m=(0, 0, -intensity_n_per_m),
                    ),
                ),
            ),
        ),
    )
    coarse = solve_linear(
        replace(simulation, model=model, force_samples_per_member=2)
    ).cases["distributed"]
    fine = solve_linear(
        replace(simulation, model=model, force_samples_per_member=9)
    ).cases["distributed"]
    coarse_peak = max(abs(sample.moment_nm[1]) for sample in coarse.members["start"])
    fine_peak = max(abs(sample.moment_nm[1]) for sample in fine.members["start"])
    assert coarse_peak == pytest.approx(0, abs=1e-8)
    assert fine_peak == pytest.approx(intensity_n_per_m * _LENGTH_M**2 / 8)
