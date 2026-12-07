"""Solver-independent 3D beam models in right-handed FLU coordinates."""

from dataclasses import dataclass, field
from math import dist, hypot, isfinite

from chassis.models.materials import Material
from chassis.models.sections import BeamSection, SectionProperties

# A 3D vector in (forward, left, up) coordinates.
type Vector3 = tuple[float, float, float]

MIN_MEMBER_LENGTH_M = 1e-6  # Minimum member length in meters to avoid numerical issues
_PARALLEL_TOLERANCE = 1e-8  # Tolerance for determining if two vectors are parallel (cross product magnitude)


@dataclass(frozen=True, kw_only=True)
class Node:
    """Define a named model point.

    Parameters
    ----------
    node_id : str
        Unique identifier within the model.
    position_m : tuple of float
        Global (forward, left, up) coordinate in meters.

    Raises
    ------
    ValueError
        If the ID is blank or the position is not a finite 3-vector.
    """

    node_id: str
    position_m: Vector3

    def __post_init__(self) -> None:
        """Validate the node ID and store an immutable coordinate."""
        if not self.node_id.strip():
            raise ValueError("node_id must not be blank")

        if len(self.position_m) != 3 or not all(map(isfinite, self.position_m)):
            raise ValueError("position_m must contain three finite coordinates")

        object.__setattr__(self, "position_m", tuple(self.position_m))


@dataclass(frozen=True, kw_only=True)
class BeamMember:
    """Define an oriented beam between two nodes.

    Parameters
    ----------
    member_id : str
        Unique identifier within the model.
    start_node_id, end_node_id : str
        Endpoints in the order that defines positive local x.
    material : Material
        Material assigned to this member.
    section : BeamSection
        Cross-section shape, such as a RectangularTube. Read its solver
        inputs from section.properties.
    local_z_reference : tuple of float, optional
        Global direction projected perpendicular to local x to define
        positive local z. Defaults to global up. Local y then follows from
        z cross x.

    Raises
    ------
    ValueError
        If identifiers are blank, endpoints are identical, or the local z
        reference is nonfinite, incorrectly sized, or zero.
    TypeError
        If the section does not provide SectionProperties.
    """

    member_id: str
    start_node_id: str
    end_node_id: str
    material: Material
    section: BeamSection
    local_z_reference: Vector3 = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        """Validate identifiers, section properties, and orientation."""
        if not all(
            s.strip() for s in (self.member_id, self.start_node_id, self.end_node_id)
        ):
            raise ValueError("member and endpoint IDs must not be blank")

        if self.start_node_id == self.end_node_id:
            raise ValueError("member endpoints must be different nodes")

        if not isinstance(getattr(self.section, "properties", None), SectionProperties):
            raise TypeError("section must provide SectionProperties via .properties")

        direction = self.local_z_reference
        length = hypot(*direction)
        if len(direction) != 3 or not isfinite(length) or length == 0:
            raise ValueError("local_z_reference must be a finite nonzero 3-vector")

        object.__setattr__(self, "local_z_reference", tuple(direction))


@dataclass(frozen=True, kw_only=True)
class BeamModel:
    """Store one connected beam frame.

    Parameters
    ----------
    nodes : tuple of Node
        Model nodes in deterministic order.
    members : tuple of BeamMember
        Beams in deterministic order.

    Raises
    ------
    ValueError
        If the model is empty, IDs or coordinates are duplicated, members
        are coincident, too short or incorrectly oriented, references are
        unresolved, or the frame is disconnected.

    Examples
    --------
    Build a one-member frame along global +X using physical node names.
    All coordinates and section dimensions are in meters.

    >>> from chassis import BeamMember, BeamModel, Material, Node, RectangularTube
    >>> rear = Node(node_id="rear_left", position_m=(0.0, 0.7, 0.0))
    >>> front = Node(node_id="front_left", position_m=(2.0, 0.7, 0.0))
    >>> steel = Material(
    ...     name="Nominal steel",
    ...     youngs_modulus_pa=200e9,
    ...     poissons_ratio=0.30,
    ...     density_kg_m3=7_850.0,
    ... )
    >>> tube = RectangularTube(width_m=0.060, height_m=0.100, thickness_m=0.004)
    >>> rail = BeamMember(
    ...     member_id="left_rail",
    ...     start_node_id=rear.node_id,
    ...     end_node_id=front.node_id,
    ...     material=steel,
    ...     section=tube,
    ... )
    >>> frame = BeamModel(nodes=(rear, front), members=(rail,))
    >>> frame.node(node_id="front_left").position_m
    (2.0, 0.7, 0.0)
    """

    nodes: tuple[Node, ...]
    members: tuple[BeamMember, ...]
    _nodes_by_id: dict[str, Node] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate geometry and cross-references before accepting a frame."""
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "members", tuple(self.members))

        if not self.nodes or not self.members:
            raise ValueError("beam model must contain nodes and members")

        nodes_by_id = {node.node_id: node for node in self.nodes}
        if len(nodes_by_id) != len(self.nodes):
            raise ValueError("node IDs must be unique")

        if len({node.position_m for node in self.nodes}) != len(self.nodes):
            raise ValueError("coincident nodes must be represented by one shared node")

        if len({member.member_id for member in self.members}) != len(self.members):
            raise ValueError("member IDs must be unique")

        # Adjacency list for the beam frame
        adjacency: dict[str, set[str]] = {node_id: set() for node_id in nodes_by_id}
        for member in self.members:
            start_id, end_id = member.start_node_id, member.end_node_id

            if start_id not in nodes_by_id or end_id not in nodes_by_id:
                raise ValueError(
                    f"member {member.member_id!r} references an unknown node"
                )

            if end_id in adjacency[start_id]:
                raise ValueError(
                    f"member {member.member_id!r} duplicates an endpoint pair"
                )

            _validate_member_geometry(
                member=member, start=nodes_by_id[start_id], end=nodes_by_id[end_id]
            )

            adjacency[start_id].add(end_id)
            adjacency[end_id].add(start_id)

        # Check that the frame is connected by traversing the adjacency graph
        pending = [self.nodes[0].node_id]
        reached = set(pending)
        while pending:
            connected = adjacency[pending.pop()] - reached
            reached.update(connected)
            pending.extend(connected)

        if len(reached) != len(self.nodes):
            raise ValueError("beam model must be connected")

        object.__setattr__(self, "_nodes_by_id", nodes_by_id)

    def node(self, node_id: str) -> Node:
        """Resolve a node identifier.

        Parameters
        ----------
        node_id : str
            Node identifier within this model.

        Returns
        -------
        Node
            Node with the requested identifier.

        Raises
        ------
        KeyError
            If the identifier is unknown.
        """
        return self._nodes_by_id[node_id]


def _validate_member_geometry(*, member: BeamMember, start: Node, end: Node) -> None:
    """Check the length and the local z reference of a resolved member.

    Parameters
    ----------
    member : BeamMember
        Member that references the nodes and defines the section orientation.
    start, end : Node
        Resolved start and end nodes.

    Raises
    ------
    ValueError
        If the length is nonfinite or too short, or the local z reference
        is parallel or nearly parallel to the beam.
    """
    length_m = dist(start.position_m, end.position_m)
    if not isfinite(length_m) or length_m < MIN_MEMBER_LENGTH_M:
        raise ValueError(f"member {member.member_id!r} has an invalid length")

    ax, ay, az = (
        (b - a) / length_m
        for a, b in zip(start.position_m, end.position_m, strict=True)
    )

    reference_length = hypot(*member.local_z_reference)
    zx, zy, zz = (value / reference_length for value in member.local_z_reference)

    # Check that local z reference is not parallel to member axis
    # Cross product of two parallel vectors is zero, so use magnitude of cross product to determine if parallel
    # If the magnitude is less than a small tolerance, consider parallel and raise an error
    if (
        hypot(ay * zz - az * zy, az * zx - ax * zz, ax * zy - ay * zx)
        < _PARALLEL_TOLERANCE
    ):
        raise ValueError(
            f"member {member.member_id!r} local z reference is parallel to its axis"
        )
