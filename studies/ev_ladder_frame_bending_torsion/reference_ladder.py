"""Reference ladder centerlines, tube sections, and axle node IDs."""

from chassis.models.geometry import LadderGeometry, RailStation
from chassis.models.sections import RectangularTube

REAR_AXLE = ("rear_left", "rear_right")
FRONT_AXLE = ("front_left", "front_right")
BENDING_REGION_LOADS_N = (
    ("crossmember-0", 5_199.30),
    ("crossmember-2", 10_349.55),
    ("crossmember-4", 3_335.40),
)


def reference_ladder_geometry(
    *, wheelbase_m: float = 2.45, overall_width_m: float = 1.52
) -> LadderGeometry:
    """Return the beam idealization of the Nawale et al. reference ladder.

    Parameters
    ----------
    wheelbase_m, overall_width_m : float, optional
        Axle spacing and outside rail width in meters. Defaults match the
        reference dimensions.

    Returns
    -------
    LadderGeometry
        Five-cross-member ladder with a stepped rail profile.

    Notes
    -----
    See docs/reference-model.md for the CAD mapping and assumed axle stations.
    """
    return LadderGeometry(
        wheelbase_m=wheelbase_m,
        overall_width_m=overall_width_m,
        # The nominal rectangular sections come from the reference design
        rail_section=RectangularTube(
            width_m=0.086,
            height_m=0.129,
            thickness_m=0.0076,
        ),
        crossmember_section=RectangularTube(
            width_m=0.055,
            height_m=0.082,
            thickness_m=0.005,
        ),
        # Interior bends scale with wheelbase
        # The end overhangs stay fixed
        rail_profile=(
            RailStation(x_m=-0.62, z_m=0.0),
            RailStation(x_m=0.0, z_m=0.0),
            RailStation(x_m=0.1069 * wheelbase_m, z_m=0.25),
            RailStation(x_m=0.8366 * wheelbase_m, z_m=0.25),
            RailStation(x_m=wheelbase_m, z_m=-0.10),
            RailStation(x_m=wheelbase_m + 0.91, z_m=-0.10),
        ),
        # Each cross-member connects the two rails at the same x station
        crossmember_x_m=(
            -0.17,
            0.1959 * wheelbase_m,
            0.4816 * wheelbase_m,
            0.7673 * wheelbase_m,
            0.9999 * wheelbase_m + 0.18,
        ),
    )
