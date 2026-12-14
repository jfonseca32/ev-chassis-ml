"""Calculate bending, direct PyNite responses, and mass for the course ladder."""

from collections.abc import Mapping
from dataclasses import replace
from math import dist

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame

from chassis.models.geometry import LadderGeometry, build_ladder
from chassis.models.materials import Material
from chassis.models.sections import RectangularTube
from chassis.solvers import solve_linear
from studies._case_metrics import case_responses, torsion_responses
from studies._fixtures import bending_simulation, torsion_simulation
from studies.ev_ladder_frame_bending_torsion import (
    BENDING_REGION_LOADS_N,
    FRONT_AXLE,
    REAR_AXLE,
    reference_ladder_geometry,
)
from studies.ml.dataset import DIMENSIONS
from studies.ml.models import ResponseModel, model_inputs, predict_target

ROLL_TORQUE_NM = 5_000.0


def design_geometry(dimensions: Mapping[str, float]) -> LadderGeometry:
    """Build the fixed course topology with the specified tube dimensions.

    Parameters
    ----------
    dimensions : mapping of str to float
        Wheelbase, frame width, and the two tube sections in meters.

    Returns
    -------
    LadderGeometry
        Reference ladder with the requested package and tube dimensions.
    """
    return replace(
        reference_ladder_geometry(
            wheelbase_m=dimensions["wheelbase_m"],
            overall_width_m=dimensions["overall_width_m"],
        ),
        rail_section=RectangularTube(
            width_m=dimensions["rail_width_m"],
            height_m=dimensions["rail_height_m"],
            thickness_m=dimensions["rail_thickness_m"],
        ),
        crossmember_section=RectangularTube(
            width_m=dimensions["crossmember_width_m"],
            height_m=dimensions["crossmember_height_m"],
            thickness_m=dimensions["crossmember_thickness_m"],
        ),
    )


def _rail_stations(
    wheelbase_m: float,
) -> tuple[list[float], NDArray[np.float64], list[float]]:
    """Locate all centerline joints and bending load stations along one rail.

    Parameters
    ----------
    wheelbase_m : float
        Distance between the rear and front axle stations, in meters.

    Returns
    -------
    tuple
        Ordered forward stations, interpolated elevations, and crossmember
        stations, in meters.
    """
    geometry = reference_ladder_geometry(wheelbase_m=wheelbase_m)
    profile_x = [station.x_m for station in geometry.rail_profile]
    profile_z = [station.z_m for station in geometry.rail_profile]
    crossmember_x = list(geometry.crossmember_x_m)
    stations = sorted({*profile_x, *crossmember_x, 0.0, wheelbase_m})
    return stations, np.interp(stations, profile_x, profile_z), crossmember_x


def symmetric_bending(frame: DataFrame) -> NDArray[np.float64]:
    """Calculate the course bending responses by equilibrium and virtual work.

    Parameters
    ----------
    frame : DataFrame
        One row per reference ladder with dimensions and Young's modulus in SI.

    Returns
    -------
    ndarray
        Peak nodal vertical deflection in mm and peak nominal stress in MPa,
        in the original row order.

    Notes
    -----
    Equal vertical loads on both rails produce identical rail motion in the
    symmetric course fixture. Solve one stepped rail with the axle reactions
    and half the applied load. To find each nodal displacement, apply a unit
    vertical load at that node and integrate the product of real and virtual
    bending moments divided by EI, plus the axial force product divided by EA.
    The section forces are constant or linear between nodes. The result
    applies to this fixture's symmetric loads, supports, and tube layout.
    """
    geometry = frame[list(DIMENSIONS)].to_numpy(dtype=float)
    young = frame["youngs_modulus_pa"].to_numpy(dtype=float)
    stations = [_rail_stations(length) for length in geometry[:, 0]]
    x = np.asarray([row[0] for row in stations], dtype=float)
    z = np.asarray([row[1] for row in stations], dtype=float)
    dx = np.diff(x, axis=1)
    dz = np.diff(z, axis=1)
    lengths = np.hypot(dx, dz)
    area_and_inertia = []
    for width, height, wall in geometry[:, 2:5]:
        tube = RectangularTube(width_m=width, height_m=height, thickness_m=wall)
        area_and_inertia.append((tube.properties.area_m2, tube.properties.iy_m4))
    properties = np.asarray(area_and_inertia, dtype=float)
    area = properties[:, 0]
    inertia = properties[:, 1]

    node_count = x.shape[1]
    applied = np.zeros((len(frame), node_count))
    rear = []
    front = []
    for index, (rail_x, _, crossmember_x) in enumerate(stations):
        rear.append(rail_x.index(0.0))
        front.append(rail_x.index(geometry[index, 0]))
        for member, force in BENDING_REGION_LOADS_N:
            station = crossmember_x[int(member.rsplit("-", 1)[1])]
            applied[index, rail_x.index(station)] = -force / 2

    # Use one cut inside each segment and evaluate its moment at both ends.
    left_of_cut = np.arange(node_count - 1)[:, None] >= np.arange(node_count)
    arm_start = (x[:, :-1, None] - x[:, None, :]) * left_of_cut
    arm_end = (x[:, 1:, None] - x[:, None, :]) * left_of_cut
    all_loads = np.concatenate(
        (
            applied[:, None, :],
            np.broadcast_to(np.eye(node_count), (len(frame), node_count, node_count)),
        ),
        axis=1,
    )

    # Global equilibrium gives the two vertical reactions for every load vector.
    front_reaction = -np.sum(all_loads * x[:, None, :], axis=-1) / geometry[:, 0, None]
    rear_reaction = -all_loads.sum(axis=-1) - front_reaction
    all_loads[np.arange(len(frame)), :, front] += front_reaction
    all_loads[np.arange(len(frame)), :, rear] += rear_reaction

    moment_start = np.einsum("npl,njl->npj", all_loads, arm_start)
    moment_end = np.einsum("npl,njl->npj", all_loads, arm_end)
    axial = (
        np.einsum("npl,jl->npj", all_loads, left_of_cut) * (dz / lengths)[:, None, :]
    )

    real_start, virtual_start = moment_start[:, :1], moment_start[:, 1:]
    real_end, virtual_end = moment_end[:, :1], moment_end[:, 1:]
    flexure = (
        (
            real_start * (2 * virtual_start + virtual_end)
            + real_end * (virtual_start + 2 * virtual_end)
        )
        * lengths[:, None, :]
        / (6 * young * inertia)[:, None, None]
    )
    axial_work = (
        axial[:, :1]
        * axial[:, 1:]
        * lengths[:, None, :]
        / (young * area)[:, None, None]
    )
    deflection = np.sum(flexure + axial_work, axis=-1)
    stress = np.abs(axial[:, 0]) / area[:, None] + (
        np.maximum(np.abs(real_start[:, 0]), np.abs(real_end[:, 0]))
        * (geometry[:, 3] / (2 * inertia))[:, None]
    )
    return np.column_stack(
        (np.abs(deflection).max(axis=1) * 1e3, stress.max(axis=1) / 1e6)
    )


def hybrid_responses(
    frame: DataFrame, torsion_model: ResponseModel
) -> NDArray[np.float64]:
    """Combine exact symmetric bending with the two learned torsion responses.

    Parameters
    ----------
    frame : DataFrame
        Course-ladder dimensions and elastic properties in SI units.
    torsion_model : ResponseModel
        Fitted response model supplying torsional stiffness and nominal stress
        for the fixed-torque course fixture.

    Returns
    -------
    ndarray
        One row per design in the course target order. Columns are deflection
        in mm, bending stress in MPa, torsional stiffness in N·m/deg, and
        torsion stress in MPa.
    """
    inputs = model_inputs(frame)
    rows = np.arange(len(frame))
    torsion = [
        predict_target(
            torsion_model.name,
            torsion_model.estimators[index],
            inputs,
            target_index=index,
            rows=rows,
        )
        for index in (2, 3)
    ]
    return np.column_stack((symmetric_bending(frame), *torsion))


def direct_responses(
    dimensions: Mapping[str, float], material: Material
) -> NDArray[np.float64]:
    """Solve both course fixtures using PyNite and return the four ML targets.

    Parameters
    ----------
    dimensions : mapping of str to float
        Reference ladder dimensions in meters.
    material : Material
        Material applied to every beam member.

    Returns
    -------
    ndarray
        Bending deflection in mm, bending stress in MPa, torsional stiffness
        in N·m/deg, and torsion stress in MPa.
    """
    geometry = design_geometry(dimensions)
    model = build_ladder(geometry=geometry, material=material)
    bending = case_responses(
        solve_linear(
            bending_simulation(
                model=model,
                front_axle=FRONT_AXLE,
                rear_axle=REAR_AXLE,
                region_loads_n=BENDING_REGION_LOADS_N,
            )
        ).cases["static_bending"]
    )
    torsion = torsion_responses(
        solve_linear(
            torsion_simulation(
                model=model,
                name="fixed_torque_torsion",
                front_axle=FRONT_AXLE,
                rear_axle=REAR_AXLE,
                force_per_side_n=ROLL_TORQUE_NM / geometry.centerline_spacing_m,
            )
        ).cases["fixed_torque_torsion"],
        front_axle=FRONT_AXLE,
        rear_axle=REAR_AXLE,
    )
    return np.asarray(
        [
            bending["peak_vertical_displacement_m"],
            bending["peak_nominal_stress_pa"],
            torsion["torsional_stiffness_nm_per_rad"],
            torsion["peak_nominal_stress_pa"],
        ],
        dtype=float,
    ) * [1e3, 1e-6, np.pi / 180, 1e-6]


def bare_frame_mass(dimensions: Mapping[str, float], material: Material) -> float:
    """Sum member length times area and density before solving.

    Parameters
    ----------
    dimensions : mapping of str to float
        Reference ladder dimensions in meters.
    material : Material
        Uniform material assigned to the bare frame.

    Returns
    -------
    float
        Bare-frame mass in kilograms.
    """
    model = build_ladder(geometry=design_geometry(dimensions), material=material)
    return sum(
        material.density_kg_m3
        * member.section.properties.area_m2
        * dist(
            model.node(member.start_node_id).position_m,
            model.node(member.end_node_id).position_m,
        )
        for member in model.members
    )
