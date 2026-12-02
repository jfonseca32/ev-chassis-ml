"""Shared axle geometry and force-couple setup for the ladder studies."""

from math import isclose

from chassis.loads import FIXED_DOFS, LoadCase, NodalLoad, Support
from chassis.model import BeamModel
from chassis.simulation import Simulation
from studies.reference_ladder import FRONT_AXLE, REAR_AXLE


def torsion_simulation_for_forces(
    *, model: BeamModel, name: str, force_per_side_n: float
) -> Simulation:
    """Build the rear-clamped torsion fixture and front force couple.

    Parameters
    ----------
    model : BeamModel
        Ladder supplying the axle geometry.
    name : str
        Name of the solved case.
    force_per_side_n : float
        Positive magnitude of each opposing vertical force in newtons.

    Returns
    -------
    Simulation
        One torsion case with no modeled self-weight.

    Raises
    ------
    ValueError
        If rear axle nodes are absent or misaligned, or the force is invalid.
    """
    axle_spacing_m(model=model, axle=REAR_AXLE)
    left, right = FRONT_AXLE
    return Simulation(
        model=model,
        supports=tuple(
            Support(node_id=node_id, restrained=FIXED_DOFS) for node_id in REAR_AXLE
        ),
        cases=(
            LoadCase(
                name=name,
                loads=(
                    NodalLoad(node_id=left, force_n=(0.0, 0.0, force_per_side_n)),
                    NodalLoad(node_id=right, force_n=(0.0, 0.0, -force_per_side_n)),
                ),
            ),
        ),
    )


def axle_spacing_m(*, model: BeamModel, axle: tuple[str, str]) -> float:
    """Resolve an axle pair aligned along global Y.

    Parameters
    ----------
    model : BeamModel
        Model supplying the axle nodes.
    axle : tuple of str
        Left and right axle node IDs, in that order.

    Returns
    -------
    float
        Positive center-to-center spacing in meters.

    Raises
    ------
    ValueError
        If the nodes are absent or are not ordered and aligned along Y.
    """
    try:
        left, right = (model.node(node_id).position_m for node_id in axle)
    except KeyError as error:
        raise ValueError(f"missing axle node {error.args[0]!r}") from error

    lx, ly, lz = left
    rx, ry, rz = right
    if ly <= ry or not (
        isclose(lx, rx, rel_tol=0, abs_tol=1e-9)
        and isclose(lz, rz, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError(f"axle nodes {axle} must align along global Y with left at +Y")
    return ly - ry
