"""Check reference geometry and load definitions."""

import pytest

from chassis.models.geometry import build_ladder
from chassis.models.loads import NodalLoad
from studies._fixtures import (
    axle_spacing_m,
    bending_simulation,
    torsion_simulation,
)
from studies.ev_ladder_frame_bending_torsion import (
    BENDING_REGION_LOADS_N,
    FRONT_AXLE,
    REAR_AXLE,
    reference_ladder_geometry,
)
from tests._materials import TEST_STEEL


def test_bending_preserves_regional_resultants() -> None:
    """Check force and moment from symmetric loads at three physical stations."""
    geometry = reference_ladder_geometry(wheelbase_m=2.7)
    model = build_ladder(geometry=geometry, material=TEST_STEEL)
    analysis = bending_simulation(
        model=model,
        front_axle=FRONT_AXLE,
        rear_axle=REAR_AXLE,
        region_loads_n=BENDING_REGION_LOADS_N,
    )

    actual_forces: dict[float, float] = {}
    roll_moment_nm = pitch_moment_nm = 0.0
    for load in analysis.cases[0].loads:
        assert isinstance(load, NodalLoad)
        x_m, y_m, _ = model.node(load.node_id).position_m
        fz_n = load.force_n[2]
        actual_forces[x_m] = actual_forces.get(x_m, 0.0) + fz_n
        roll_moment_nm += y_m * fz_n
        pitch_moment_nm -= x_m * fz_n

    rear_m, _, center_m, _, front_m = geometry.crossmember_x_m
    assert actual_forces == pytest.approx(
        {rear_m: -5_199.30, center_m: -10_349.55, front_m: -3_335.40}
    )
    assert sum(actual_forces.values()) == pytest.approx(-18_884.25)
    assert roll_moment_nm == pytest.approx(0.0, abs=1e-10)
    assert pitch_moment_nm == pytest.approx(
        rear_m * 5_199.30 + center_m * 10_349.55 + front_m * 3_335.40
    )
    assert analysis.cases[0].gravity_m_s2 == 0.0


@pytest.mark.parametrize("width_m", [1.35, 1.65])
def test_torsion_load_presets_use_distinct_scaling(width_m: float) -> None:
    """Compare fixed torque with fixed force across different widths.

    Parameters
    ----------
    width_m : float
        Outside rail width of the generated ladder.
    """
    geometry = reference_ladder_geometry(overall_width_m=width_m)
    model = build_ladder(geometry=geometry, material=TEST_STEEL)
    torque_case = torsion_simulation(
        front_axle=FRONT_AXLE,
        rear_axle=REAR_AXLE,
        model=model,
        name="fixed_torque_torsion",
        force_per_side_n=5_000.0 / axle_spacing_m(model=model, axle=FRONT_AXLE),
    ).cases[0]
    paper_case = torsion_simulation(
        front_axle=FRONT_AXLE,
        rear_axle=REAR_AXLE,
        model=model,
        name="paper_torsion",
        force_per_side_n=11_246.0,
    ).cases[0]

    assert torque_case.name != paper_case.name
    for case, expected_nm in (
        (torque_case, 5_000.0),
        (paper_case, 11_246.0 * geometry.centerline_spacing_m),
    ):
        force_n = roll_nm = 0.0
        targets: set[str] = set()
        for load in case.loads:
            assert isinstance(load, NodalLoad)
            targets.add(load.node_id)
            fz_n = load.force_n[2]
            force_n += fz_n
            roll_nm += fz_n * model.node(load.node_id).position_m[1]
        assert targets == {"front_left", "front_right"}
        assert force_n == pytest.approx(0.0)
        assert roll_nm == pytest.approx(expected_nm)


def test_torsion_rejects_invalid_force() -> None:
    """Reject a zero per-side force before building the loading fixture."""
    model = build_ladder(geometry=reference_ladder_geometry(), material=TEST_STEEL)

    with pytest.raises(
        ValueError, match="force_per_side_n must be finite and positive"
    ):
        torsion_simulation(
            front_axle=FRONT_AXLE,
            rear_axle=REAR_AXLE,
            model=model,
            name="fixed_torque_torsion",
            force_per_side_n=0.0,
        )
