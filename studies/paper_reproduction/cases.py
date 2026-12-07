"""Paper-derived bending and torsion simulation definitions."""

from chassis.loads import LoadCase, NodalLoad, Support
from chassis.model import BeamModel
from chassis.simulation import Simulation
from studies._fixtures import axle_spacing_m, torsion_simulation_for_forces
from studies.reference_ladder import FRONT_AXLE, REAR_AXLE


def bending_simulation(*, model: BeamModel) -> Simulation:
    """Map the paper's component forces to the reference ladder.

    Parameters
    ----------
    model : BeamModel
        Five-cross-member ladder with the named front and rear axle nodes,
        such as a model from ``build_ladder``.

    Returns
    -------
    Simulation
        One bending case. Regional loads are split evenly across the two
        endpoints of the rear, middle, and front cross-members. Axle nodes
        are restrained vertically with additional in-plane restraints at
        the rear to prevent rigid-body motion.

    Raises
    ------
    ValueError
        If the required cross-members are absent, or axle nodes are absent
        or misaligned.

    Notes
    -----
    The load resultants and their application positions approximate the
    component loading shown in Nawale et al. Extra self-weight is disabled.
    """
    axle_spacing_m(model=model, axle=REAR_AXLE)
    axle_spacing_m(model=model, axle=FRONT_AXLE)
    crossmembers = {
        member.member_id: member
        for member in model.members
        if member.member_id.startswith("crossmember-")
    }
    if crossmembers.keys() != {f"crossmember-{index}" for index in range(5)}:
        raise ValueError(
            "reference bending requires five numbered ladder cross-members"
        )

    loads = tuple(
        NodalLoad(node_id=node_id, force_n=(0.0, 0.0, -force_n / 2))
        for member_id, force_n in (
            ("crossmember-0", 5_199.30),
            ("crossmember-2", 10_349.55),
            ("crossmember-4", 3_335.40),
        )
        for node_id in (
            crossmembers[member_id].start_node_id,
            crossmembers[member_id].end_node_id,
        )
    )
    return Simulation(
        model=model,
        supports=(
            Support(node_id="rear_left", restrained=("DX", "DY", "DZ")),
            Support(node_id="rear_right", restrained=("DX", "DZ")),
            Support(node_id="front_left", restrained=("DZ",)),
            Support(node_id="front_right", restrained=("DZ",)),
        ),
        cases=(LoadCase(name="static_bending", loads=loads),),
    )


def torsion_simulation(*, model: BeamModel) -> Simulation:
    """Approximate the 11,246 N per-side load shown in the paper's Figure 10.

    Parameters
    ----------
    model : BeamModel
        Ladder model with the named front and rear axle nodes.

    Returns
    -------
    Simulation
        A separate comparison case with fixed force on each side.
        Its torque scales with the front axle spacing.

    Raises
    ------
    ValueError
        If axle nodes are absent or misaligned.
    """
    axle_spacing_m(model=model, axle=FRONT_AXLE)
    return torsion_simulation_for_forces(
        model=model, name="paper_torsion", force_per_side_n=11_246.0
    )
