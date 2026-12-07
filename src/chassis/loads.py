"""Solver-independent loads and supports for linear static analysis."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from chassis.model import Vector3

type DegreeOfFreedom = Literal[
    "DX", "DY", "DZ", "RX", "RY", "RZ"
]  # Degrees of freedom in the global FLU frame

FIXED_DOFS: tuple[DegreeOfFreedom, ...] = (
    "DX",
    "DY",
    "DZ",
    "RX",
    "RY",
    "RZ",
)  # Fixed degrees of freedom
_ZERO: Vector3 = (
    0.0,
    0.0,
    0.0,
)  # Zero vector for forces, moments, and force per length


@dataclass(frozen=True, kw_only=True)
class Support:
    """Restrain one or more global degrees of freedom at a node.

    Parameters
    ----------
    node_id : str
        Target node's ID in the beam model.
    restrained : tuple of DegreeOfFreedom
        Global translation or rotation components held at zero.

    Raises
    ------
    ValueError
        If the node ID is blank or the restraint list is empty, duplicated,
        or contains an unknown component.

    Notes
    -----
    - The class uses node_id instead of a Node instance in order to make sweeping chassis changes easier. E.g. if sweeping number of beams, but applying the same support to rear left node,
    name the node "rear_left" on all models.
    - The restraints are applied in the linear static analysis, and the solver will enforce these constraints when assembling the global stiffness matrix and solving for displacements.
    - The class does not perform any checks on the physical feasibility of the restraints (e.g., whether they would lead to a statically indeterminate structure).
    """

    node_id: str
    restrained: tuple[DegreeOfFreedom, ...]

    def __post_init__(self) -> None:
        """Validate the target and freeze the restraint list."""
        dofs = tuple(self.restrained)

        if not self.node_id.strip():
            raise ValueError("support node_id must not be blank")
        if not dofs or len(set(dofs)) != len(dofs) or not set(dofs) <= set(FIXED_DOFS):
            raise ValueError(
                "restrained must contain distinct global degrees of freedom"
            )

        object.__setattr__(self, "restrained", dofs)


################################################
##### Load Types
################################################


@dataclass(frozen=True, kw_only=True)
class NodalLoad:
    """Apply a force, moment, or both at a node in the global FLU frame.

    Parameters
    ----------
    node_id : str
        Target node's ID.
    force_n : tuple of float, optional
        Global force components in newtons, ordered X, Y, Z.
    moment_nm : tuple of float, optional
        Global moments in newton-meters, ordered about X, Y, Z.

    Raises
    ------
    ValueError
        If the ID is blank or a vector is malformed or nonfinite.

    Notes
    -----
    - The class uses node_id instead of a Node instance in order to make sweeping chassis changes easier.
    E.g. if sweeping number of beams, but applying the same support to rear left node, name the node "rear_left" on all models.
    - The force and moment components are applied in the linear static analysis, and the solver will enforce these loads when assembling the global stiffness matrix and solving for displacements.
    """

    node_id: str
    force_n: Vector3 = _ZERO
    moment_nm: Vector3 = _ZERO

    def __post_init__(self) -> None:
        """Check the target ID and vector components."""
        if not self.node_id.strip():
            raise ValueError("load node_id must not be blank")
        object.__setattr__(
            self, "force_n", _finite_vector(value=self.force_n, field="force_n")
        )
        object.__setattr__(
            self, "moment_nm", _finite_vector(value=self.moment_nm, field="moment_nm")
        )


@dataclass(frozen=True, kw_only=True)
class MemberPointLoad:
    """Apply a concentrated global force or moment along a beam.

    Parameters
    ----------
    member_id : str
        Target beam's ID.
    distance_from_start_m : float
        Distance along local x from the member's start node, in meters.
    force_n : tuple of float, optional
        Force along global X, Y, Z, in newtons.
    moment_nm : tuple of float, optional
        Moment about global X, Y, Z, in newton-meters.

    Raises
    ------
    ValueError
        If the ID is blank, the distance is negative or nonfinite, or a
        vector is malformed or nonfinite.

    Notes
    -----
    - The class uses member_id instead of a BeamMember instance in order to make sweeping chassis changes easier.
    E.g. if sweeping number of beams, but applying the same load to the front left member, name the member "front_left" on all models.
    The solver checks that the distance lies within the member during analysis.
    - The force and moment components are applied in the linear static analysis, and the solver will enforce these loads when
    assembling the global stiffness matrix and solving for displacements.
    - The class does not perform any checks on the physical feasibility of the loads
    (e.g., whether they would lead to a statically indeterminate structure or exceed material limits).
    """

    member_id: str
    distance_from_start_m: float
    force_n: Vector3 = _ZERO
    moment_nm: Vector3 = _ZERO

    def __post_init__(self) -> None:
        """Validate the target, distance, and vector components."""
        if not self.member_id.strip():
            raise ValueError("load member_id must not be blank")
        if not isfinite(self.distance_from_start_m) or self.distance_from_start_m < 0:
            raise ValueError("distance_from_start_m must be finite and nonnegative")

        object.__setattr__(
            self, "force_n", _finite_vector(value=self.force_n, field="force_n")
        )
        object.__setattr__(
            self, "moment_nm", _finite_vector(value=self.moment_nm, field="moment_nm")
        )


@dataclass(frozen=True, kw_only=True)
class MemberLineLoad:
    """Apply a force per unit length that varies linearly along a beam.

    Parameters
    ----------
    member_id : str
        Target beam's ID.
    start_force_n_per_m, end_force_n_per_m : tuple of float
        Global X, Y, Z load intensities at the segment endpoints.
    start_m : float, optional
        Segment start measured from the member start, in meters.
    end_m : float or None, optional
        Segment end measured from the member start, in meters. None means
        the end of the member.

    Raises
    ------
    ValueError
        If the ID, intensities, or interval are invalid.

    Notes
    -----
    The load is applied as a distributed load along the member, with the intensities
    varying linearly between the start and end points.
    """

    member_id: str
    start_force_n_per_m: Vector3
    end_force_n_per_m: Vector3
    start_m: float = 0.0
    end_m: float | None = None

    def __post_init__(self) -> None:
        """Check interval ordering and the two load intensity vectors."""
        if not self.member_id.strip():
            raise ValueError("load member_id must not be blank")

        if not isfinite(self.start_m) or self.start_m < 0:
            raise ValueError("start_m must be finite and nonnegative")
        if self.end_m is not None and (
            not isfinite(self.end_m) or self.end_m <= self.start_m
        ):
            raise ValueError("end_m must be finite and greater than start_m")

        for field, vector in (
            ("start_force_n_per_m", self.start_force_n_per_m),
            ("end_force_n_per_m", self.end_force_n_per_m),
        ):
            object.__setattr__(self, field, _finite_vector(value=vector, field=field))


type Load = NodalLoad | MemberPointLoad | MemberLineLoad  # Union of all load types


################################################
##### Load Cases and Analyses for Linear Static Analysis
################################################


@dataclass(frozen=True, kw_only=True)
class LoadCase:
    """Define all loads applied together in one static simulation.

    Parameters
    ----------
    name : str
        Unique case name within the analysis.
    loads : tuple of Load, optional
        Explicit nodal and member loads.
    gravity_m_s2 : float, optional
        Nonnegative acceleration used to add modeled member self-weight
        along global -Z. Defaults to zero.
    loads_include_member_weight : bool, optional
        True if the explicit loads already represent the modeled members'
        weight. This prevents adding that self-weight again in the same case.

    Raises
    ------
    ValueError
        If the name or gravity is invalid, or member weight is counted twice.
    """

    name: str
    loads: tuple[Load, ...] = ()
    gravity_m_s2: float = 0.0
    loads_include_member_weight: bool = False

    def __post_init__(self) -> None:
        """Validate the case name and its self-weight policy."""
        if not self.name.strip():
            raise ValueError("load case name must not be blank")

        if not isfinite(self.gravity_m_s2) or self.gravity_m_s2 < 0:
            raise ValueError("gravity_m_s2 must be finite and nonnegative")

        if self.loads_include_member_weight and self.gravity_m_s2:
            raise ValueError("load case counts member self-weight twice")

        object.__setattr__(self, "loads", tuple(self.loads))


@dataclass(frozen=True, kw_only=True)
class StaticAnalysis:
    """Analyze independent load cases under a shared support set.

    Parameters
    ----------
    supports : tuple of Support
        Restrictions that apply to every case in this analysis.
    cases : tuple of LoadCase
        At least one named load case. Each case is solved as specified and
        returned under its own name.

    Raises
    ------
    ValueError
        If no cases are provided, case names repeat, or a node has more
        than one support definition.
    """

    supports: tuple[Support, ...]
    cases: tuple[LoadCase, ...]

    def __post_init__(self) -> None:
        """Validate unique case names and one support per node."""
        supports = tuple(self.supports)
        cases = tuple(self.cases)
        if not cases or len({case.name for case in cases}) != len(cases):
            raise ValueError("analysis needs at least one case and unique case names")
        if len({support.node_id for support in supports}) != len(supports):
            raise ValueError("specify one support per node")
        object.__setattr__(self, "supports", supports)
        object.__setattr__(self, "cases", cases)


def _finite_vector(*, value: Vector3, field: str) -> Vector3:
    """Validate and copy a global vector.

    Parameters
    ----------
    value : tuple of float
        Three components of a force, moment, or force per length.
    field : str
        Field name used in validation errors.

    Returns
    -------
    tuple of float
        Validated three-component vector.

    Raises
    ------
    ValueError
        If the vector does not contain three finite components.
    """
    vector = tuple(value)
    if len(vector) != 3 or not all(map(isfinite, vector)):
        raise ValueError(f"{field} must contain three finite components")
    return vector[0], vector[1], vector[2]
