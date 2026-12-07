"""Build the reference ladder's bending and torsion load cases and supports."""

from math import isclose

from chassis._validation import require_positive_finite
from chassis.models.loads import FIXED_DOFS, LoadCase, NodalLoad, Support
from chassis.models.model import BeamModel
from chassis.models.simulation import Simulation
from studies.reference_ladder import FRONT_AXLE, REAR_AXLE

BENDING_REGION_LOADS_N = (
    ("crossmember-0", 5_199.30),
    ("crossmember-2", 10_349.55),
    ("crossmember-4", 3_335.40),
)


def torsion_simulation(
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
        If axle nodes are absent or misaligned, or the force is invalid.
    """
    # A common x and z on each axle keeps the front load pair aligned along Y
    require_positive_finite(force_per_side_n=force_per_side_n)
    axle_spacing_m(model=model, axle=FRONT_AXLE)
    axle_spacing_m(model=model, axle=REAR_AXLE)

    # Upward on the left and downward on the right gives positive roll in FLU
    left, right = FRONT_AXLE
    return Simulation(
        model=model,
        supports=tuple(
            Support(node_id=node_id, restrained=FIXED_DOFS) for node_id in REAR_AXLE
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
    # Axle nodes must exist and be aligned along global Y to apply the loads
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

    # Split each published regional resultant between the two rail joints
    loads = tuple(
        NodalLoad(
            node_id=node_id,
            force_n=(0.0, 0.0, -force_n / 2),
        )
        for member_id, force_n in BENDING_REGION_LOADS_N
        for node_id in (
            crossmembers[member_id].start_node_id,
            crossmembers[member_id].end_node_id,
        )
    )

    # The rear in-plane restraints prevent rigid-body motion
    # All axle rotations remain free in this bending fixture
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
