"""Unit tests for ladder-frame geometry and axle node IDs."""

from dataclasses import replace

import pytest

from chassis.models.geometry import RailStation, build_ladder
from studies.ev_ladder_frame_bending_torsion import reference_ladder_geometry
from tests._materials import TEST_STEEL


class TestRailStation:
    """Check coordinates before building a rail profile."""

    def test_rejects_nonfinite_elevation(self) -> None:
        """Reject an elevation that cannot define a centerline."""
        with pytest.raises(ValueError, match="finite"):
            RailStation(x_m=0.0, z_m=float("inf"))


class TestLadderGeometry:
    """Check dimensions, stations, and transverse member intersections."""

    def test_distinguishes_all_three_widths(self) -> None:
        """Check outside width, centerline spacing, and clear span."""
        geometry = reference_ladder_geometry()
        assert geometry.overall_width_m == pytest.approx(1.520)
        assert geometry.centerline_spacing_m == pytest.approx(1.434)
        assert geometry.clear_span_m == pytest.approx(1.348)

    def test_rejects_invalid_width_and_stations(self) -> None:
        """Reject overlapping rails, out-of-order stations, and lost axle coverage."""
        geometry = reference_ladder_geometry()
        with pytest.raises(ValueError, match="clear span"):
            replace(geometry, overall_width_m=0.16)
        with pytest.raises(ValueError, match="increasing"):
            replace(geometry, crossmember_x_m=(1.0, 0.5))
        with pytest.raises(ValueError, match="cover both axle stations"):
            replace(geometry, wheelbase_m=4.0)
        with pytest.raises(ValueError, match="lie on the rail profile"):
            replace(geometry, crossmember_x_m=(10.0,))

    def test_rejects_crossing_transverse_members(self) -> None:
        """Reject intersecting diagonals and braces crossing a cross-member."""
        geometry = reference_ladder_geometry()
        with pytest.raises(ValueError, match="must not cross"):
            replace(
                geometry, crossmember_x_m=(2.0,), brace_spans=((0.0, 1.0), (1.0, 0.0))
            )
        with pytest.raises(ValueError, match="must not cross"):
            replace(geometry, crossmember_x_m=(1.0,), brace_spans=((0.0, 2.0),))


def test_reference_ladder_has_expected_connections_and_axle_positions() -> None:
    """Check the reference graph, FLU axle nodes, and transverse locations."""
    geometry = reference_ladder_geometry()
    frame = build_ladder(geometry=geometry, material=TEST_STEEL)
    crossmembers = [m for m in frame.members if m.member_id.startswith("crossmember-")]
    assert len(frame.nodes) == 22
    assert len(frame.members) == 25
    assert len(crossmembers) == 5
    assert all(m.section is geometry.crossmember_section for m in crossmembers)
    assert all(
        member.section is geometry.rail_section
        for member in frame.members
        if "-rail-" in member.member_id
    )
    assert frame.node("rear_left").position_m == pytest.approx((0, 0.717, 0))
    assert frame.node("front_right").position_m == pytest.approx((2.45, -0.717, -0.10))

    stations = (-0.17, 0.479955, 1.17992, 1.879885, 2.629755)
    heights = (0.0, 0.25, 0.25, 0.25, -0.10)
    for member, x_m, z_m in zip(crossmembers, stations, heights, strict=True):
        assert frame.node(member.start_node_id).position_m == pytest.approx(
            (x_m, -0.717, z_m)
        )
        assert frame.node(member.end_node_id).position_m == pytest.approx(
            (x_m, 0.717, z_m)
        )
        assert member.local_z_reference == (0.0, 0.0, 1.0)


def test_axle_ids_survive_changes_to_other_rail_stations() -> None:
    """Keep physical IDs fixed and number other nodes rear to front."""
    geometry = reference_ladder_geometry(wheelbase_m=2.8)
    changed = replace(geometry, crossmember_x_m=(-0.4, *geometry.crossmember_x_m))
    baseline_frame = build_ladder(geometry=geometry, material=TEST_STEEL)
    changed_frame = build_ladder(geometry=changed, material=TEST_STEEL)

    for side in ("right", "left"):
        for axle, expected_x in (("rear", 0.0), ("front", 2.8)):
            node_id = f"{axle}_{side}"
            assert changed_frame.node(node_id) == baseline_frame.node(node_id)
            assert changed_frame.node(node_id).position_m[0] == pytest.approx(
                expected_x
            )

        ordinary_nodes = [
            node for node in changed_frame.nodes if node.node_id.startswith(f"{side}-")
        ]
        assert [node.node_id for node in ordinary_nodes] == [
            f"{side}-{index}" for index in range(len(ordinary_nodes))
        ]
        x_positions = [node.position_m[0] for node in ordinary_nodes]
        assert x_positions == sorted(x_positions)
        assert changed_frame.node(f"{side}-0").position_m[0] == pytest.approx(-0.62)
        assert changed_frame.node(f"{side}-1").position_m[0] == pytest.approx(-0.4)


def test_custom_brace_splits_rails_at_its_connections() -> None:
    """Check that a custom diagonal attaches to interpolated rail nodes."""
    geometry = replace(
        reference_ladder_geometry(), crossmember_x_m=(1.0,), brace_spans=((0.1, 0.2),)
    )
    frame = build_ladder(geometry=geometry, material=TEST_STEEL)
    brace = next(member for member in frame.members if member.member_id == "brace-0")
    right = frame.node(brace.start_node_id)
    left = frame.node(brace.end_node_id)
    assert right.position_m == pytest.approx((0.1, -0.717, 0.095454459))
    assert left.position_m == pytest.approx((0.2, 0.717, 0.190908917))
    for node in (right, left):
        rail_members = [
            m
            for m in frame.members
            if "-rail-" in m.member_id
            and node.node_id in (m.start_node_id, m.end_node_id)
        ]
        assert len(rail_members) == 2
