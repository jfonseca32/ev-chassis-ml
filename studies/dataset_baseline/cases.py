"""Standardized load definitions for comparable training runs."""

from chassis._validation import require_positive_finite
from chassis.model import BeamModel
from chassis.simulation import Simulation
from studies._fixtures import axle_spacing_m, torsion_simulation_for_forces
from studies.reference_ladder import FRONT_AXLE


def fixed_torque_torsion(*, model: BeamModel, torque_nm: float = 5_000.0) -> Simulation:
    """Apply a fixed positive roll torque for comparison across designs.

    Parameters
    ----------
    model : BeamModel
        Ladder model with the named front and rear axle nodes.
    torque_nm : float, optional
        Positive applied global X torque in newton-meters.

    Returns
    -------
    Simulation
        One torsion case with opposing front vertical forces sized by
        the front centerline spacing. Both rear axle nodes are fixed.

    Raises
    ------
    ValueError
        If the torque is invalid or axle nodes are absent or misaligned.
    """
    require_positive_finite(torque_nm=torque_nm)
    spacing_m = axle_spacing_m(model=model, axle=FRONT_AXLE)
    return torsion_simulation_for_forces(
        model=model, name="fixed_torque_torsion", force_per_side_n=torque_nm / spacing_m
    )
