"""Solver-independent results for linear beam analyses."""

from dataclasses import dataclass

from chassis.models.loads import LoadCase
from chassis.models.model import BeamModel, Vector3
from chassis.models.simulation import Simulation


@dataclass(frozen=True, kw_only=True)
class NodeResult:
    """Report displacements and support reactions in global FLU coordinates.

    Attributes
    ----------
    displacement_m : tuple of float
        Translation in meters along X, Y, Z.
    rotation_rad : tuple of float
        Rotation in radians about X, Y, Z.
    reaction_force_n : tuple of float
        Reaction force in newtons along X, Y, Z.
    reaction_moment_nm : tuple of float
        Reaction moment in newton-meters about X, Y, Z.
    """

    displacement_m: Vector3
    rotation_rad: Vector3
    reaction_force_n: Vector3
    reaction_moment_nm: Vector3


@dataclass(frozen=True, kw_only=True)
class MemberSample:
    """Report internal forces at one position in the member's local frame.

    Attributes
    ----------
    distance_from_start_m : float
        Distance along local x from the start node in meters.
    force_n : tuple of float
        Axial force and local y and z shear forces in newtons.
    moment_nm : tuple of float
        Torque and local y and z bending moments in newton-meters.

    Notes
    -----
    Internal force signs follow the backend convention. Samples are
    discrete and may miss a peak between sample positions.
    """

    distance_from_start_m: float
    force_n: Vector3
    moment_nm: Vector3


@dataclass(frozen=True, kw_only=True)
class CaseResult:
    """Report one solved load case.

    Attributes
    ----------
    model : BeamModel
        Geometry, sections, and materials shared with the linear result.
    load_case : LoadCase
        Applied loads for this solved case.
    nodes : dict of str to NodeResult
        Global nodal results keyed by node ID.
    members : dict of str to tuple of MemberSample
        Samples keyed by member ID, ordered by distance from the member start.
    """

    model: BeamModel
    load_case: LoadCase
    nodes: dict[str, NodeResult]
    members: dict[str, tuple[MemberSample, ...]]


@dataclass(frozen=True, kw_only=True)
class LinearResult:
    """Record the inputs and solved cases from one linear static analysis.

    Attributes
    ----------
    simulation : Simulation
        Original model, supports, load cases, and output sampling setting.
    cases : dict of str to CaseResult
        Results keyed by load case name.
    solver_version : str
        Version of the installed solver package.
    elapsed_s : float
        Wall time in seconds for validation, assembly, solve, and extraction.
    """

    simulation: Simulation
    cases: dict[str, CaseResult]
    solver_version: str
    elapsed_s: float
