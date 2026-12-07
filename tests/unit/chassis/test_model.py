"""Unit tests for the solver-independent beam graph."""

from dataclasses import replace

import pytest

from chassis import BeamMember, BeamModel, Node, RectangularTube
from chassis.materials import REFERENCE_STEEL


@pytest.fixture
def simple_frame() -> BeamModel:
    """Provide a sample beam in the forward direction.

    Returns
    -------
    BeamModel
        One two-meter beam with two named nodes.
    """
    return BeamModel(
        nodes=(
            Node(node_id="a", position_m=(0.0, 0.0, 0.0)),
            Node(node_id="b", position_m=(2.0, 0.0, 0.0)),
        ),
        members=(
            BeamMember(
                member_id="rail",
                start_node_id="a",
                end_node_id="b",
                material=REFERENCE_STEEL,
                section=RectangularTube(
                    width_m=0.060, height_m=0.100, thickness_m=0.004
                ),
            ),
        ),
    )


class TestNode:
    """Check node construction in the FLU coordinate system."""

    def test_rejects_nonfinite_coordinate(self) -> None:
        """Reject undefined positions before the node enters a frame."""
        with pytest.raises(ValueError, match="finite"):
            Node(node_id="invalid", position_m=(0.0, float("nan"), 0.0))


class TestBeamMember:
    """Check the invariants that do not require a full frame."""

    def test_rejects_bare_section_properties(self, simple_frame: BeamModel) -> None:
        """Reject the old constructor input of bare properties.

        Parameters
        ----------
        simple_frame : BeamModel
            Frame containing a member with a tube section.
        """
        member = simple_frame.members[0]
        with pytest.raises(TypeError, match="section must provide SectionProperties"):
            replace(member, section=member.section.properties)

    def test_rejects_a_self_loop(self, simple_frame: BeamModel) -> None:
        """Reject a beam with the same node at both ends.

        Parameters
        ----------
        simple_frame : BeamModel
            Valid beam used to isolate the endpoint error.
        """
        with pytest.raises(ValueError, match="different nodes"):
            replace(simple_frame.members[0], end_node_id="a")


class TestBeamModel:
    """Check node resolution and relationships between components."""

    def test_resolves_node_ids(self, simple_frame: BeamModel) -> None:
        """Resolve an existing node and reject an unknown ID.

        Parameters
        ----------
        simple_frame : BeamModel
            Frame with two named nodes.
        """
        assert simple_frame.node("b") is simple_frame.nodes[1]
        with pytest.raises(KeyError, match="rear"):
            simple_frame.node("rear")

    def test_rejects_unknown_references(self, simple_frame: BeamModel) -> None:
        """Check member endpoints during construction.

        Parameters
        ----------
        simple_frame : BeamModel
            Frame with a member connecting two nodes.
        """
        bad_member = replace(simple_frame.members[0], end_node_id="missing")
        with pytest.raises(ValueError, match="member .* unknown node"):
            replace(simple_frame, members=(bad_member,))

    def test_rejects_duplicate_nodes_and_members(self, simple_frame: BeamModel) -> None:
        """Reject ambiguous IDs, coincident nodes, and doubled beams.

        Parameters
        ----------
        simple_frame : BeamModel
            Valid frame to which duplicates are added.
        """
        a, b = simple_frame.nodes
        member = simple_frame.members[0]
        with pytest.raises(ValueError, match="node IDs"):
            replace(simple_frame, nodes=(a, b, replace(b, position_m=(3.0, 0.0, 0.0))))
        with pytest.raises(ValueError, match="coincident nodes"):
            replace(simple_frame, nodes=(a, b, replace(b, node_id="c")))
        with pytest.raises(ValueError, match="member IDs"):
            replace(simple_frame, members=(member, member))
        reversed_member = replace(
            member, member_id="reversed", start_node_id="b", end_node_id="a"
        )
        with pytest.raises(ValueError, match="duplicates an endpoint pair"):
            replace(simple_frame, members=(member, reversed_member))

    def test_rejects_invalid_member_geometry(self, simple_frame: BeamModel) -> None:
        """Reject tiny members and section references parallel to a member.

        Parameters
        ----------
        simple_frame : BeamModel
            Valid frame with an up-oriented beam section.
        """
        a, b = simple_frame.nodes
        with pytest.raises(ValueError, match="invalid length"):
            replace(simple_frame, nodes=(a, replace(b, position_m=(1e-7, 0.0, 0.0))))
        with pytest.raises(ValueError, match="local z reference is parallel"):
            replace(simple_frame, nodes=(a, replace(b, position_m=(0.0, 0.0, 2.0))))

    def test_rejects_disconnected_nodes(self, simple_frame: BeamModel) -> None:
        """Reject a model containing an unconnected node.

        Parameters
        ----------
        simple_frame : BeamModel
            Frame to which the isolated node is added.
        """
        isolated = Node(node_id="isolated", position_m=(0.0, 1.0, 0.0))
        with pytest.raises(ValueError, match="connected"):
            replace(simple_frame, nodes=(*simple_frame.nodes, isolated))
