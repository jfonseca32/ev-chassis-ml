"""Generate symmetric ladder frames from longitudinal rail stations."""

from dataclasses import dataclass
from itertools import count, pairwise
from math import isfinite

from chassis._validation import require_positive_finite
from chassis.materials import Material
from chassis.model import BeamMember, BeamModel, Node
from chassis.sections import BeamSection, RectangularTube

type BraceSpan = tuple[
    float, float
]  # (right_x_m, left_x_m) stations of a diagonal brace


@dataclass(frozen=True, kw_only=True)
class RailStation:
    """Define one point on the rail centerline profile.

    Parameters
    ----------
    x_m, z_m : float
        Forward and upward coordinates in meters.

    Raises
    ------
    ValueError
        If either coordinate is nonfinite.
    """

    x_m: float
    z_m: float

    def __post_init__(self) -> None:
        """Check that both station coordinates are finite."""
        if not isfinite(self.x_m) or not isfinite(self.z_m):
            raise ValueError("rail station x_m and z_m must be finite")


@dataclass(frozen=True, kw_only=True)
class LadderGeometry:
    """Define two identical rails and the beams that join them.

    Parameters
    ----------
    wheelbase_m : float
        Distance between axle stations in meters. The rear is at x = 0
        and the front is at x = wheelbase_m.
    overall_width_m : float
        Outside-to-outside rail width in meters.
    rail_section : RectangularTube
        Tube section whose outside width sets the lateral rail spacing.
    crossmember_section : BeamSection
        Cross-section for transverse members and braces.
    rail_profile : tuple of RailStation
        Rail centerline stations from rear to front. Intermediate
        elevations are linearly interpolated.
    crossmember_x_m : tuple of float
        Stations of cross-members perpendicular to the vehicle centerline
        in plan view, in increasing order.
    brace_spans : tuple of tuple of float, optional
        Pairs of right and left endpoint stations for diagonal braces.

    Raises
    ------
    ValueError
        If widths do not leave a clear span, stations are invalid,
        or transverse members would intersect without a shared endpoint.
    """

    wheelbase_m: float
    overall_width_m: float
    rail_section: RectangularTube
    crossmember_section: BeamSection
    rail_profile: tuple[RailStation, ...]
    crossmember_x_m: tuple[float, ...]
    brace_spans: tuple[BraceSpan, ...] = ()

    def __post_init__(self) -> None:
        """Validate dimensional constraints and supported member connectivity."""
        require_positive_finite(
            wheelbase_m=self.wheelbase_m, overall_width_m=self.overall_width_m
        )
        if self.clear_span_m <= 0:
            raise ValueError("overall width must leave a clear span between rails")

        profile = tuple(self.rail_profile)
        stations = tuple(self.crossmember_x_m)
        braces = tuple((right_x, left_x) for right_x, left_x in self.brace_spans)

        if len(profile) < 2 or any(a.x_m >= b.x_m for a, b in pairwise(profile)):
            raise ValueError("rail profile must contain increasing x stations")

        first_x_m, last_x_m = profile[0].x_m, profile[-1].x_m
        if not first_x_m <= 0 < self.wheelbase_m <= last_x_m:
            raise ValueError("rail profile must cover both axle stations")
        if not stations or any(a >= b for a, b in pairwise(stations)):
            raise ValueError("cross-members require distinct, increasing x stations")
        if any(right == left for right, left in braces):
            raise ValueError("diagonal brace endpoints must have different x stations")

        spans = tuple((x, x) for x in stations) + braces
        if any(not first_x_m <= x <= last_x_m for span in spans for x in span):
            raise ValueError(
                "cross-member and brace stations must lie on the rail profile"
            )

        # Sorting endpoints on one rail exposes any reversed order on the other.
        for first, second in pairwise(sorted(spans)):
            if first == second:
                raise ValueError("transverse members must have distinct endpoint pairs")
            if first[1] > second[1]:
                raise ValueError("transverse members must not cross in plan view")

        object.__setattr__(self, "rail_profile", profile)
        object.__setattr__(self, "crossmember_x_m", stations)
        object.__setattr__(self, "brace_spans", braces)

    @property
    def centerline_spacing_m(self) -> float:
        """Return the lateral distance between rail centerlines.

        Returns
        -------
        float
            Centerline spacing in meters.
        """
        return self.overall_width_m - self.rail_section.width_m

    @property
    def clear_span_m(self) -> float:
        """Return the lateral distance between the inside rail faces.

        Returns
        -------
        float
            Clear span in meters.
        """
        return self.centerline_spacing_m - self.rail_section.width_m


def build_ladder(*, geometry: LadderGeometry, material: Material) -> BeamModel:
    """Build a connected beam graph with named axle nodes.

    Parameters
    ----------
    geometry : LadderGeometry
        Rail profile, section dimensions, and transverse member stations.
    material : Material
        Material assigned to all members in this ladder.

    Returns
    -------
    BeamModel
        Beam centerlines and named axle nodes in global FLU coordinates.

    Raises
    ------
    ValueError
        If generated members or nodes violate beam model constraints, such
        as rail stations that create a segment below the minimum length.

    Notes
    -----
    Axle nodes use physical IDs such as front_left. Other nodes on each
    rail are numbered from zero in order of increasing global x.
    """
    nodes: list[Node] = []
    members: list[BeamMember] = []
    node_ids: dict[tuple[str, float], str] = {}
    rail_xs = {station.x_m for station in geometry.rail_profile}
    axle_at_x = {0.0: "rear", geometry.wheelbase_m: "front"}
    shared_xs = rail_xs.union(geometry.crossmember_x_m, axle_at_x)
    half_spacing = geometry.centerline_spacing_m / 2

    for side, y_m, brace_index in (
        ("right", -half_spacing, 0),
        ("left", half_spacing, 1),
    ):
        stations = sorted(
            shared_xs.union(span[brace_index] for span in geometry.brace_spans)
        )
        ordinary_indices = count()
        for x_m in stations:
            axle = axle_at_x.get(x_m)
            node_id = f"{axle}_{side}" if axle else f"{side}-{next(ordinary_indices)}"
            node_ids[side, x_m] = node_id
            z_m = _rail_height(geometry.rail_profile, x_m)
            nodes.append(Node(node_id=node_id, position_m=(x_m, y_m, z_m)))
        for index, (start_x, end_x) in enumerate(pairwise(stations)):
            members.append(
                BeamMember(
                    member_id=f"{side}-rail-{index}",
                    start_node_id=node_ids[side, start_x],
                    end_node_id=node_ids[side, end_x],
                    material=material,
                    section=geometry.rail_section,
                )
            )

    crossmember_spans = tuple((x, x) for x in geometry.crossmember_x_m)
    for kind, spans in (
        ("crossmember", crossmember_spans),
        ("brace", geometry.brace_spans),
    ):
        for index, (right_x, left_x) in enumerate(spans):
            members.append(
                BeamMember(
                    member_id=f"{kind}-{index}",
                    start_node_id=node_ids["right", right_x],
                    end_node_id=node_ids["left", left_x],
                    material=material,
                    section=geometry.crossmember_section,
                )
            )

    return BeamModel(nodes=tuple(nodes), members=tuple(members))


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
        rail_section=RectangularTube(width_m=0.086, height_m=0.129, thickness_m=0.0076),
        crossmember_section=RectangularTube(
            width_m=0.055, height_m=0.082, thickness_m=0.005
        ),
        rail_profile=(
            RailStation(x_m=-0.62, z_m=0.0),
            RailStation(x_m=0.0, z_m=0.0),
            RailStation(x_m=0.1069 * wheelbase_m, z_m=0.25),
            RailStation(x_m=0.8366 * wheelbase_m, z_m=0.25),
            RailStation(x_m=wheelbase_m, z_m=-0.10),
            RailStation(x_m=wheelbase_m + 0.91, z_m=-0.10),
        ),
        crossmember_x_m=(
            -0.17,
            0.1959 * wheelbase_m,
            0.4816 * wheelbase_m,
            0.7673 * wheelbase_m,
            0.9999 * wheelbase_m + 0.18,
        ),
    )


def _rail_height(profile: tuple[RailStation, ...], x_m: float) -> float:
    """Interpolate the rail centerline height at a longitudinal station.

    Parameters
    ----------
    profile : tuple of RailStation
        Ordered rail profile with at least two points.
    x_m : float
        Forward coordinate in meters within the profile.

    Returns
    -------
    float
        Upward coordinate in meters.

    Raises
    ------
    ValueError
        If the station lies outside the profile.
    """
    for start, end in pairwise(profile):
        if x_m == start.x_m:
            return start.z_m
        if start.x_m < x_m < end.x_m:
            fraction = (x_m - start.x_m) / (end.x_m - start.x_m)
            return start.z_m + fraction * (end.z_m - start.z_m)
    if x_m == profile[-1].x_m:
        return profile[-1].z_m
    raise ValueError(f"station {x_m} lies outside the rail profile")
