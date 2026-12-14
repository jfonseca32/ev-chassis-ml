"""Translate a beam model and static loads to PyNite."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import version
from io import StringIO
from logging import getLogger
from math import atan2, degrees, hypot, isfinite
from time import perf_counter

from Pynite import FEModel3D
from Pynite.PhysMember import PhysMember

from chassis.models.loads import (
    LoadCase,
    MemberLineLoad,
    MemberPointLoad,
    NodalLoad,
)
from chassis.models.materials import Material
from chassis.models.model import BeamModel, Vector3
from chassis.models.sections import SectionProperties
from chassis.models.simulation import Simulation
from chassis.results import CaseResult, LinearResult, MemberSample, NodeResult

# PyNite direction codes for global force and moment components
_FORCES = ("FX", "FY", "FZ")
_MOMENTS = ("MX", "MY", "MZ")
_LOGGER = getLogger(__name__)


class SolverError(RuntimeError):
    """Report a PyNite failure with diagnostics printed during analysis.

    Parameters
    ----------
    message : str
        Description of the failure and the analysis or case it affected.
    solver_output : str, optional
        Captured PyNite standard output and standard error.

    Attributes
    ----------
    solver_output : str
        Verbatim captured output for callers that log diagnostics separately.
    """

    def __init__(self, message: str, *, solver_output: str = "") -> None:
        """Store solver diagnostics and include them in the exception message.

        Parameters
        ----------
        message : str
            Description of the failed analysis or load case.
        solver_output : str, optional
            Captured solver diagnostics, also stored as an attribute.
        """
        self.solver_output: str = solver_output
        if output := solver_output.strip():
            message = f"{message}\n\nPyNite output:\n{output}"
        super().__init__(message)


class UnstableModelError(SolverError):
    """Report a mechanism or a rigid-body mode identified by PyNite."""


def solve_linear(simulation: Simulation) -> LinearResult:
    """Solve named load cases independently under one support set.

    Parameters
    ----------
    simulation : Simulation
        Model in global FLU coordinates, supports, load cases, and output sampling.

    Returns
    -------
    LinearResult
        Global nodal results and local member force samples in SI units.

    Raises
    ------
    ValueError
        If a referenced ID or member load position is invalid, or PyNite
        finds an intermediate node that would implicitly split a member.
    UnstableModelError
        If PyNite identifies a singular stiffness matrix or unstable DOFs.
    SolverError
        If the solver fails for another reason or returns nonfinite results.

    Notes
    -----
    PyNite prints its diagnostics. Capturing them temporarily redirects
    process-wide streams. Use separate processes for concurrent solves.
    Successful solves emit a completion message at the INFO log level.
    """
    model = simulation.model
    started = perf_counter()  # Time the solver and result extraction for reporting
    backend, load_positions_by_case = _prepare_model(simulation)

    # Run the solver and capture its output for diagnostics if it fails
    output = StringIO()
    try:
        with redirect_stdout(output), redirect_stderr(output):
            backend.analyze_linear(check_stability=True)  # Run the solver
    except Exception as error:
        reason = str(error) or type(error).__name__
        case_names = ", ".join(repr(case.name) for case in simulation.cases)
        if (
            "stiffness matrix is singular" in reason.lower()
            or "unstable node" in reason.lower()
        ):
            raise UnstableModelError(
                f"PyNite found an unstable model for cases {case_names}: {reason}",
                solver_output=output.getvalue(),
            ) from error
        raise SolverError(
            f"PyNite linear analysis failed for cases {case_names}: {reason}",
            solver_output=output.getvalue(),
        ) from error

    for member in backend.members.values():
        if len(member.sub_members) != 1:
            raise ValueError(
                f"member {member.name!r} contains an intermediate node; "
                "split it explicitly in the beam model"
            )

    # Extract results for each case and reject nonfinite values
    results: dict[str, CaseResult] = {}
    for case in simulation.cases:
        try:
            results[case.name] = _read_case(
                backend=backend,
                model=model,
                load_case=case,
                force_samples_per_member=simulation.force_samples_per_member,
                extra_positions_m=load_positions_by_case[case.name],
            )
        except Exception as error:
            raise SolverError(
                f"failed to recover results for {case.name!r}: {error}",
                solver_output=output.getvalue(),
            ) from error

    result = LinearResult(
        simulation=simulation,
        cases=results,
        solver_version=version("PyNiteFEA"),
        elapsed_s=perf_counter() - started,
    )
    _LOGGER.info(
        "Solved %s in %.3f s (%d nodes, %d members)",
        ", ".join(results),
        result.elapsed_s,
        len(model.nodes),
        len(model.members),
    )
    return result


def _prepare_model(
    simulation: Simulation,
) -> tuple[FEModel3D, dict[str, dict[str, set[float]]]]:
    """Translate a simulation to a PyNite model ready to render or solve.

    Parameters
    ----------
    simulation : Simulation
        Beam geometry, support restraints, and independent load cases.

    Returns
    -------
    tuple
        PyNite model with supports and loads, and load locations by case
        and member for force sampling after the solve.
    """
    backend = _build_model(simulation.model)
    for support in simulation.supports:
        if support.node_id not in backend.nodes:
            raise ValueError(f"support references unknown node {support.node_id!r}")

        restrained = support.restrained

        # Get all restraints of the support
        backend.def_support(
            node_name=support.node_id,
            support_DX="DX" in restrained,
            support_DY="DY" in restrained,
            support_DZ="DZ" in restrained,
            support_RX="RX" in restrained,
            support_RY="RY" in restrained,
            support_RZ="RZ" in restrained,
        )

    # Apply loads and record their positions along each member for result extraction
    load_positions_by_case: dict[str, dict[str, set[float]]] = {}
    for case in simulation.cases:
        load_positions_by_case[case.name] = _add_case(backend, case)

        # PyNite solves combinations internally, each public case has unit factor
        backend.add_load_combo(name=case.name, factors={case.name: 1.0})

    return backend, load_positions_by_case


def _build_model(model: BeamModel) -> FEModel3D:
    """Create PyNite geometry with the same section axes as the domain graph.

    Parameters
    ----------
    model : BeamModel
        Validated domain geometry, materials, and sections.

    Returns
    -------
    FEModel3D
        Unloaded PyNite model.
    """
    backend = FEModel3D()
    for node in model.nodes:
        # Pass the project's global FLU coordinates directly to PyNite.
        x, y, z = node.position_m
        backend.add_node(name=node.node_id, X=x, Y=y, Z=z)

    materials: dict[Material, str] = {}
    sections: dict[SectionProperties, str] = {}
    for member in model.members:
        material = member.material
        properties = member.section.properties

        # Add materials, sections, and members to the backend
        if material not in materials:
            materials[material] = backend.add_material(
                name=f"material-{len(materials)}",
                E=material.youngs_modulus_pa,
                G=material.shear_modulus_pa,
                nu=material.poissons_ratio,
                rho=material.density_kg_m3,
                fy=material.yield_strength_pa,
            )
        if properties not in sections:
            sections[properties] = backend.add_section(
                name=f"section-{len(sections)}",
                A=properties.area_m2,
                Iy=properties.iy_m4,
                Iz=properties.iz_m4,
                J=properties.j_m4,
            )
        backend.add_member(
            name=member.member_id,
            i_node=member.start_node_id,
            j_node=member.end_node_id,
            material_name=materials[material],
            section_name=sections[properties],
        )

        backend_member = backend.members[member.member_id]
        backend_member.rotation = _roll_degrees(
            member=backend_member, z_reference=member.local_z_reference
        )

    return backend


def _roll_degrees(*, member: PhysMember, z_reference: Vector3) -> float:
    """Find the roll from PyNite's default axes to the requested local z axis.

    Parameters
    ----------
    member : PhysMember
        PyNite member with zero roll.
    z_reference : tuple of float
        Direction in global coordinates. The domain model already verified
        that its projection onto the cross-section plane is nonzero.

    Returns
    -------
    float
        Signed right-hand rotation about local x, in degrees.
    """
    transform = member.T()
    norm = hypot(*z_reference)
    y, z = (
        sum(
            float(transform[row, i]) * (value / norm)
            for i, value in enumerate(z_reference)
        )  # Project the reference onto the member's local axes
        for row in (1, 2)
    )
    # Positive roll rotates local +z toward local -y by the right-hand rule
    return degrees(atan2(-y, z))


def _add_case(backend: FEModel3D, case: LoadCase) -> dict[str, set[float]]:
    """Apply loads and record their positions along each member for result extraction.

    Parameters
    ----------
    backend : FEModel3D
        PyNite geometry receiving the loads.
    case : LoadCase
        One group of actions in global FLU coordinates.

    Returns
    -------
    dict of str to set of float
        Point-load positions and line-load endpoints in meters, keyed by member ID.

    Raises
    ------
    ValueError
        If a target does not exist or a load lies outside its member.
    """
    positions_m: dict[str, set[float]] = {}
    for load in case.loads:
        # Apply nonzero components of the nodal load to the backend
        if isinstance(load, NodalLoad):
            if load.node_id not in backend.nodes:
                raise ValueError(
                    f"case {case.name!r} references unknown node {load.node_id!r}"
                )

            for direction, value in zip(
                _FORCES + _MOMENTS, load.force_n + load.moment_nm, strict=True
            ):
                if value:
                    backend.add_node_load(
                        node_name=load.node_id,
                        direction=direction,
                        P=value,
                        case=case.name,
                    )
            continue
        if load.member_id not in backend.members:
            raise ValueError(
                f"case {case.name!r} references unknown member {load.member_id!r}"
            )

        # Apply nonzero components of the member load to the backend
        length_m = backend.members[load.member_id].L()
        member_positions_m = positions_m.setdefault(load.member_id, set())

        # Apply point load to the backend
        if isinstance(load, MemberPointLoad):
            if load.distance_from_start_m > length_m:
                raise ValueError(
                    f"point load outside member {load.member_id!r} in case {case.name!r}"
                )
            member_positions_m.add(load.distance_from_start_m)
            for direction, value in zip(
                _FORCES + _MOMENTS, load.force_n + load.moment_nm, strict=True
            ):
                if value:
                    backend.add_member_pt_load(
                        member_name=load.member_id,
                        direction=direction,
                        P=value,
                        x=load.distance_from_start_m,
                        case=case.name,
                    )

        # Apply line load to the backend
        elif isinstance(load, MemberLineLoad):
            end_m = length_m if load.end_m is None else load.end_m
            if not load.start_m < end_m <= length_m:
                raise ValueError(
                    f"line load outside member {load.member_id!r} in case {case.name!r}"
                )
            member_positions_m.update((load.start_m, end_m))
            for direction, w1, w2 in zip(
                _FORCES, load.start_force_n_per_m, load.end_force_n_per_m, strict=True
            ):
                if w1 or w2:
                    backend.add_member_dist_load(
                        member_name=load.member_id,
                        direction=direction,
                        w1=w1,
                        w2=w2,
                        x1=load.start_m,
                        x2=end_m,
                        case=case.name,
                    )

    # Add self-weight to the backend if requested
    if case.gravity_m_s2:
        # PyNite uses factor * rho * A. Convert kg/m**3 to downward weight here
        backend.add_member_self_weight(
            global_direction="FZ", factor=-case.gravity_m_s2, case=case.name
        )

    return positions_m


def _read_case(
    *,
    backend: FEModel3D,
    model: BeamModel,
    load_case: LoadCase,
    force_samples_per_member: int,
    extra_positions_m: dict[str, set[float]],
) -> CaseResult:
    """Extract one load case's results. Rejects nonfinite results. Samples are sorted by distance from the member start.

    Parameters
    ----------
    backend : FEModel3D
        Solved PyNite model.
    model : BeamModel
        Frame used in the solve.
    load_case : LoadCase
        Applied loads for the matching PyNite combination.
    force_samples_per_member : int
        Number of evenly spaced member force samples.
    extra_positions_m : dict of str to set of float
        Additional distances from the member start, marked by applied loads.
        Needed to ensure that point-load positions and line-load endpoints are included in the results.

    Returns
    -------
    CaseResult
        Global nodal results and sorted local member samples.
    """
    name = load_case.name
    # Extract nodal results
    nodes = {
        node_id: NodeResult(
            displacement_m=_result_vector(node.DX[name], node.DY[name], node.DZ[name]),
            rotation_rad=_result_vector(node.RX[name], node.RY[name], node.RZ[name]),
            reaction_force_n=_result_vector(
                node.RxnFX[name], node.RxnFY[name], node.RxnFZ[name]
            ),
            reaction_moment_nm=_result_vector(
                node.RxnMX[name], node.RxnMY[name], node.RxnMZ[name]
            ),
        )
        for node_id, node in backend.nodes.items()
    }

    # Extract member results
    members: dict[str, tuple[MemberSample, ...]] = {}
    for member_id, member in backend.members.items():
        length_m = member.L()
        sample_positions_m = {
            length_m * (i / (force_samples_per_member - 1))
            for i in range(force_samples_per_member)
        }  # Evenly spaced positions along the member, including both ends
        sample_positions_m.update(
            extra_positions_m.get(member_id, ())
        )  # Extra positions from applied loads

        members[member_id] = tuple(
            MemberSample(
                distance_from_start_m=x_m,
                force_n=_result_vector(
                    member.axial(x_m, name),
                    member.shear("Fy", x_m, name),
                    member.shear("Fz", x_m, name),
                ),
                moment_nm=_result_vector(
                    member.torque(x_m, name),
                    member.moment("My", x_m, name),
                    member.moment("Mz", x_m, name),
                ),
            )
            for x_m in sorted(sample_positions_m)
        )

    return CaseResult(model=model, load_case=load_case, nodes=nodes, members=members)


def _result_vector(x: float, y: float, z: float) -> Vector3:
    """Return finite built-in floats from three backend values.

    Parameters
    ----------
    x, y, z : float
        Backend values in axis order.

    Returns
    -------
    tuple of float
        Three finite values.

    Raises
    ------
    ValueError
        If a component is not finite.
    """
    vector = float(x), float(y), float(z)
    if not all(map(isfinite, vector)):
        raise ValueError("PyNite returned a nonfinite result")
    return vector
