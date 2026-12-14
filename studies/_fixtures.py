"""Build bending and torsion fixtures at caller-selected frame locations."""

from math import isclose

from chassis._validation import require_positive_finite
from chassis.models.loads import FIXED_DOFS, LoadCase, NodalLoad, Support
from chassis.models.model import BeamModel
from chassis.models.simulation import Simulation


def torsion_simulation(
    *,
    model: BeamModel,
    name: str,
    front_axle: tuple[str, str],
    rear_axle: tuple[str, str],
    force_per_side_n: float,
) -> Simulation:
    """Build the rear-clamped torsion fixture and front force couple.

    Parameters
    ----------
    model : BeamModel
        Ladder supplying the axle geometry.
    name : str
        Name of the solved case.
    front_axle, rear_axle : tuple of str
        Left and right node IDs for each axle, in that order.
    force_per_side_n : float
        Positive magnitude of each opposing vertical force in newtons.

    Returns
    -------
    Simulation
        One torsion case with no modeled self-weight.

    Raises
    ------
    ValueError
        If axle nodes are absent or misaligned, or the force is invalid.
    """
    # A common x and z on each axle keeps the front load pair aligned along Y
    require_positive_finite(force_per_side_n=force_per_side_n)
    axle_spacing_m(model=model, axle=front_axle)
    axle_spacing_m(model=model, axle=rear_axle)

    # Upward on the left and downward on the right gives positive roll in FLU
    left, right = front_axle
    return Simulation(
        model=model,
        supports=tuple(
            Support(node_id=node_id, restrained=FIXED_DOFS) for node_id in rear_axle
        ),  # Rear axle nodes are fully fixed to prevent rigid-body motion
        cases=(
            LoadCase(
                name=name,
                loads=(
                    NodalLoad(
                        node_id=left,
                        force_n=(0.0, 0.0, force_per_side_n),
                    ),  # Upward on the left
                    NodalLoad(
                        node_id=right,
                        force_n=(0.0, 0.0, -force_per_side_n),
                    ),  # Downward on the right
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
    rx, ry, rz = right  # Define left and right nodes

    # The node order fixes the sign of the spacing and the applied roll moment
    if ly <= ry or not (
        isclose(lx, rx, rel_tol=0, abs_tol=1e-9)
        and isclose(lz, rz, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError(f"axle nodes {axle} must align along global Y with left at +Y")
    return ly - ry


def bending_simulation(
    *,
    model: BeamModel,
    front_axle: tuple[str, str],
    rear_axle: tuple[str, str],
    region_loads_n: tuple[tuple[str, float], ...],
) -> Simulation:
    """Distribute vertical loads across specified members with axle supports.

    Parameters
    ----------
    model : BeamModel
        Frame supplying the loaded members and axle nodes.
    front_axle, rear_axle : tuple of str
        Left and right node IDs for each axle, in that order.
    region_loads_n : tuple of tuple of str and float
        Member ID and positive downward force in newtons for each region.

    Returns
    -------
    Simulation
        One bending case. Regional loads are split evenly across the two
        endpoints of each specified member. Axle nodes
        are restrained vertically with additional in-plane restraints at
        the rear to prevent rigid-body motion.

    Raises
    ------
    ValueError
        If a load magnitude is invalid, a named member is absent, or axle
        nodes are absent or misaligned.

    Notes
    -----
    The load resultants and their application positions approximate the
    component loading shown in Nawale et al. Extra self-weight is disabled.
    """
    # Axle nodes must exist and be aligned along global Y to apply the loads
    axle_spacing_m(model=model, axle=rear_axle)
    axle_spacing_m(model=model, axle=front_axle)
    members = {member.member_id: member for member in model.members}

    loads = []
    for member_id, force_n in region_loads_n:
        require_positive_finite(force_n=force_n)
        if member_id not in members:
            raise ValueError(f"missing bending load member {member_id!r}")
        member = members[member_id]
        loads.extend(
            NodalLoad(node_id=node_id, force_n=(0.0, 0.0, -force_n / 2))
            for node_id in (member.start_node_id, member.end_node_id)
        )

    # The rear in-plane restraints prevent rigid-body motion
    # All axle rotations remain free in this bending fixture
    return Simulation(
        model=model,
        supports=(
            Support(node_id=rear_axle[0], restrained=("DX", "DY", "DZ")),
            Support(node_id=rear_axle[1], restrained=("DX", "DZ")),
            Support(node_id=front_axle[0], restrained=("DZ",)),
            Support(node_id=front_axle[1], restrained=("DZ",)),
        ),
        cases=(LoadCase(name="static_bending", loads=tuple(loads)),),
    )
