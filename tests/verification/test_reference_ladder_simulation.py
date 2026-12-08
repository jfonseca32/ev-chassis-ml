"""Verify the complete reference simulations on the ladder beam graph."""

from dataclasses import replace

import pytest

from chassis.analysis.metrics import (
    FrameMass,
    NominalStress,
    PeakVerticalDeflection,
    RelativeTwist,
    TorsionalStiffness,
)
from chassis.models.geometry import build_ladder
from chassis.models.loads import NodalLoad
from chassis.models.model import BeamModel
from chassis.results import LinearResult
from chassis.solvers import solve_linear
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


def _assert_vertical_equilibrium(*, result: LinearResult) -> None:
    """Balance vertical loads, support reactions, and roll and pitch moments.

    Parameters
    ----------
    result : LinearResult
        Solved case with support forces and moments.
    """
    model = result.simulation.model
    analysis = result.simulation
    load_case = analysis.cases[0]
    case_result = result.cases[load_case.name]
    force_z_n = moment_x_nm = moment_y_nm = 0.0
    for load in load_case.loads:
        assert isinstance(load, NodalLoad)
        x_m, y_m, _ = model.node(load.node_id).position_m
        fz_n = load.force_n[2]
        force_z_n += fz_n
        moment_x_nm += y_m * fz_n
        moment_y_nm -= x_m * fz_n

    for support in analysis.supports:
        x_m, y_m, z_m = model.node(support.node_id).position_m
        reaction = case_result.nodes[support.node_id]
        fx_n, fy_n, fz_n = reaction.reaction_force_n
        mx_nm, my_nm, _ = reaction.reaction_moment_nm
        force_z_n += fz_n
        moment_x_nm += y_m * fz_n - z_m * fy_n + mx_nm
        moment_y_nm += z_m * fx_n - x_m * fz_n + my_nm

    assert (force_z_n, moment_x_nm, moment_y_nm) == pytest.approx(
        (0.0, 0.0, 0.0), abs=1e-7
    )


def test_reference_simulations_balance_reactions() -> None:
    """Verify both fixtures and the returned engineering metrics."""
    model = build_ladder(geometry=reference_ladder_geometry(), material=TEST_STEEL)
    bending = bending_simulation(
        model=model,
        front_axle=FRONT_AXLE,
        rear_axle=REAR_AXLE,
        region_loads_n=BENDING_REGION_LOADS_N,
    )
    torsion = replace(
        torsion_simulation(
            front_axle=FRONT_AXLE,
            rear_axle=REAR_AXLE,
            model=model,
            name="fixed_torque_torsion",
            force_per_side_n=4_200.0 / axle_spacing_m(model=model, axle=FRONT_AXLE),
        ),
        force_samples_per_member=6,
    )
    bending_result = solve_linear(bending)
    torsion_result = solve_linear(torsion)
    _assert_vertical_equilibrium(result=bending_result)
    _assert_vertical_equilibrium(result=torsion_result)
    assert torsion_result.simulation.model is model
    assert torsion_result.simulation is torsion
    assert torsion_result.simulation.force_samples_per_member == 6

    bending_case = bending_result.cases[bending.cases[0].name]
    torsion_case = torsion_result.cases[torsion.cases[0].name]
    assert torsion_case.model is model
    assert torsion_case.load_case is torsion.cases[0]
    twist_rad = RelativeTwist(
        result=torsion_case, front_nodes=FRONT_AXLE, rear_nodes=REAR_AXLE
    ).calculate()
    stiffness = TorsionalStiffness(
        result=torsion_case, front_nodes=FRONT_AXLE, rear_nodes=REAR_AXLE
    ).calculate()
    assert FrameMass(result=bending_result).calculate() > 0
    _, displacement_m = PeakVerticalDeflection(result=bending_case).calculate()
    assert abs(displacement_m) > 0
    assert twist_rad > 0
    assert stiffness * twist_rad == pytest.approx(4_200.0)
    with pytest.raises(ValueError, match="pure nodal roll couple"):
        TorsionalStiffness(
            result=bending_case, front_nodes=FRONT_AXLE, rear_nodes=REAR_AXLE
        ).calculate()
    for case in (bending_case, torsion_case):
        stress = NominalStress(result=case).calculate()
        assert stress.peak.equivalent_pa > 0
        assert stress.governing_yield is None


def _reference_deflection_and_stiffness(*, model: BeamModel) -> tuple[float, float]:
    """Measure peak deflection and torsional stiffness on the reference fixtures.

    Parameters
    ----------
    model : BeamModel
        Ladder with the reference load and measurement locations.

    Returns
    -------
    tuple of float
        Absolute peak vertical deflection in meters and stiffness in N·m/rad.
    """
    bending = bending_simulation(
        model=model,
        front_axle=FRONT_AXLE,
        rear_axle=REAR_AXLE,
        region_loads_n=BENDING_REGION_LOADS_N,
    )
    torsion = torsion_simulation(
        front_axle=FRONT_AXLE,
        rear_axle=REAR_AXLE,
        model=model,
        name="fixed_torque_torsion",
        force_per_side_n=5_000.0 / axle_spacing_m(model=model, axle=FRONT_AXLE),
    )
    bending_case = solve_linear(bending).cases[bending.cases[0].name]
    torsion_case = solve_linear(torsion).cases[torsion.cases[0].name]
    _, displacement_m = PeakVerticalDeflection(result=bending_case).calculate()
    stiffness = TorsionalStiffness(
        result=torsion_case, front_nodes=FRONT_AXLE, rear_nodes=REAR_AXLE
    ).calculate()
    return abs(displacement_m), stiffness


def test_chassis_response_scales_with_youngs_modulus() -> None:
    """Double elastic stiffness at fixed geometry and loads."""
    geometry = reference_ladder_geometry()
    baseline = build_ladder(geometry=geometry, material=TEST_STEEL)
    stiffer_material = replace(
        TEST_STEEL,
        youngs_modulus_pa=2 * TEST_STEEL.youngs_modulus_pa,
        shear_modulus_pa=None,
    )
    stiffer = build_ladder(geometry=geometry, material=stiffer_material)
    baseline_deflection, baseline_stiffness = _reference_deflection_and_stiffness(
        model=baseline
    )
    stiffer_deflection, stiffer_stiffness = _reference_deflection_and_stiffness(
        model=stiffer
    )

    assert stiffer_deflection == pytest.approx(baseline_deflection / 2)
    assert stiffer_stiffness == pytest.approx(2 * baseline_stiffness)


def test_reference_simulation_rejects_near_zero_twist() -> None:
    """Reject a twist too small for a useful torque-to-angle ratio."""
    model = build_ladder(geometry=reference_ladder_geometry(), material=TEST_STEEL)
    analysis = torsion_simulation(
        front_axle=FRONT_AXLE,
        rear_axle=REAR_AXLE,
        model=model,
        name="fixed_torque_torsion",
        force_per_side_n=1e-10 / axle_spacing_m(model=model, axle=FRONT_AXLE),
    )
    result = solve_linear(analysis).cases[analysis.cases[0].name]

    with pytest.raises(ValueError, match="twist is too small"):
        TorsionalStiffness(
            result=result, front_nodes=FRONT_AXLE, rear_nodes=REAR_AXLE
        ).calculate()
