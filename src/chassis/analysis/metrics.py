"""Calculate engineering metrics from linear beam results in SI units."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import dist, hypot, isclose
from typing import Literal

from chassis.models.loads import LoadCase, NodalLoad
from chassis.models.model import BeamMember, BeamModel
from chassis.models.sections import CircularTube, RectangularTube
from chassis.results import CaseResult, LinearResult, MemberSample

_MIN_TWIST_RAD = 1e-12  # constant to avoid divide-by-zero in torsional stiffness


class BaseMetricator(ABC):
    """Define one operation for a metric calculated from solved results."""

    @abstractmethod
    def calculate(self) -> object:
        """Calculate the concrete metric from its configured inputs.

        Returns
        -------
        object
            Value or structured report specified by the concrete metric.
        """


@dataclass(frozen=True, kw_only=True)
class FrameMass(BaseMetricator):
    """Calculate total beam mass from geometry and materials.

    Parameters
    ----------
    result : LinearResult
        Solved simulation containing member geometry and materials.
    """

    result: LinearResult

    def calculate(self) -> float:
        """Sum the member masses in kilograms.

        Returns
        -------
        float
            Modeled mass, excluding connection overlaps and welds.
        """
        model = self.result.simulation.model
        return sum(
            member.material.density_kg_m3
            * member.section.properties.area_m2
            * dist(
                model.node(member.start_node_id).position_m,
                model.node(member.end_node_id).position_m,
            )
            for member in model.members
        )


@dataclass(frozen=True, kw_only=True)
class PeakVerticalDeflection(BaseMetricator):
    """Measure the largest absolute vertical displacement at a solved node.

    Parameters
    ----------
    result : CaseResult
        Selected solved case with nodal displacements.

    Notes
    -----
    An interior displacement peak between model nodes can be missed.
    """

    result: CaseResult

    def calculate(self) -> tuple[str, float]:
        """Find the node with the largest absolute vertical displacement.

        Returns
        -------
        tuple of str and float
            Governing node ID and signed global Z displacement in meters.
            Ties use result order.

        Raises
        ------
        ValueError
            If the result has no nodes.
        """
        nodes = self.result.nodes
        if not nodes:
            raise ValueError("vertical deflection requires nodal results")
        node_id = max(nodes, key=lambda key: abs(nodes[key].displacement_m[2]))
        return node_id, nodes[node_id].displacement_m[2]


@dataclass(frozen=True, kw_only=True)
class PeakMoment(BaseMetricator):
    """Locate a selected member's largest absolute sampled bending moment.

    Parameters
    ----------
    result : CaseResult
        Solved case containing the member.
    member_id : str
        Member whose moment samples are examined.
    component : {"My", "Mz"}
        Local bending moment component.
    """

    result: CaseResult
    member_id: str
    component: Literal["My", "Mz"]

    def calculate(self) -> MemberSample:
        """Find the sample with the largest absolute bending moment.

        Returns
        -------
        MemberSample
            Governing sample and its position. Ties use sample order.

        Raises
        ------
        KeyError
            If the member is unknown.
        ValueError
            If the member has no moment samples.
        """
        samples = self.result.members[self.member_id]
        if not samples:
            raise ValueError(f"member {self.member_id!r} has no moment samples")
        component_index = {"My": 1, "Mz": 2}[self.component]
        return max(samples, key=lambda sample: abs(sample.moment_nm[component_index]))


@dataclass(frozen=True, kw_only=True)
class NominalStressSample:
    """Report recovery of nominal stress at one sampled member section.

    Attributes
    ----------
    member_id : str
        ID of the sampled member.
    distance_from_start_m : float
        Position along local x in meters.
    normal_pa : float
        Largest absolute axial-plus-bending normal stress in the section.
    torsional_shear_pa : float
        Outer surface torsional shear magnitude in pascals.
    equivalent_pa : float
        Nominal von Mises stress in pascals using those two contributions.
    yield_safety_factor : float or None
        Local yield strength divided by equivalent stress. None if the
        material has no yield strength or the equivalent stress is zero.
    """

    member_id: str
    distance_from_start_m: float
    normal_pa: float
    torsional_shear_pa: float
    equivalent_pa: float
    yield_safety_factor: float | None


@dataclass(frozen=True, kw_only=True)
class StressResponse:
    """Identify the stress and yield checks that govern a load case.

    Attributes
    ----------
    peak : NominalStressSample
        Sample with the largest nominal equivalent stress.
    governing_yield : NominalStressSample or None
        Sample with the lowest yield safety factor. None if any member
        with nonzero recovered stress lacks yield data or all stress is zero.
    """

    peak: NominalStressSample
    governing_yield: NominalStressSample | None


@dataclass(frozen=True, kw_only=True)
class NominalStress(BaseMetricator):
    """Recover peak nominal stress and the governing yield check.

    Parameters
    ----------
    result : CaseResult
        Selected solved case with a model and rectangular or circular tube
        force and moment samples.

    Notes
    -----
    Recovery combines axial and biaxial bending normal stress with torsional
    shear at the same member position. Rectangular tubes use the thin-wall
    closed-section approximation. Transverse shear, warping stress, local
    buckling, and joint stress concentrations are omitted.
    """

    result: CaseResult

    def calculate(self) -> StressResponse:
        """Recover stresses from the stored samples and section properties.

        Returns
        -------
        StressResponse
            Peak equivalent stress and governing yield check, if available.

        Raises
        ------
        ValueError
            If result member IDs differ from the model or a member has no samples.
        TypeError
            If a section shape has no stress recovery formula.
        """
        result = self.result
        model = result.model
        if result.members.keys() != {member.member_id for member in model.members}:
            raise ValueError("member result IDs must match the beam model")

        member_peaks: list[NominalStressSample] = []
        for member in model.members:
            samples = result.members[member.member_id]
            if not samples:
                raise ValueError(f"member {member.member_id!r} has no force samples")
            member_peaks.append(
                max(
                    (
                        _sample_stress(member=member, sample=sample)
                        for sample in samples
                    ),
                    key=lambda stress: stress.equivalent_pa,
                )
            )

        governing_yield: NominalStressSample | None = None
        lowest_factor = float("inf")
        for stress in member_peaks:
            if not stress.equivalent_pa:
                continue
            factor = stress.yield_safety_factor
            if factor is None:
                governing_yield = None
                break
            if factor < lowest_factor:
                governing_yield = stress
                lowest_factor = factor

        return StressResponse(
            peak=max(member_peaks, key=lambda stress: stress.equivalent_pa),
            governing_yield=governing_yield,
        )


@dataclass(frozen=True, kw_only=True)
class RelativeTwist(BaseMetricator):
    """Estimate relative roll about global X from two measuring stations.

    Parameters
    ----------
    result : CaseResult
        Selected solved case with the model and nodal displacements.
    front_nodes, rear_nodes : tuple of str
        Left and right node IDs for each pair, in that order.
    """

    result: CaseResult
    front_nodes: tuple[str, str]
    rear_nodes: tuple[str, str]

    def calculate(self) -> float:
        """Subtract rear roll from front roll using the small-angle relation.

        Returns
        -------
        float
            Relative twist in radians.

        Raises
        ------
        ValueError
            If either pair is misaligned with global Y or reversed.
        KeyError
            If a measurement node is unknown.
        """
        rolls_rad: list[float] = []
        for left, right in (self.front_nodes, self.rear_nodes):
            lx, ly, lz = self.result.model.node(left).position_m
            rx, ry, rz = self.result.model.node(right).position_m
            if ly <= ry or not (
                isclose(lx, rx, rel_tol=0, abs_tol=1e-9)
                and isclose(lz, rz, rel_tol=0, abs_tol=1e-9)
            ):
                raise ValueError("measurement nodes must align along Y with left at +Y")
            dz_m = (
                self.result.nodes[left].displacement_m[2]
                - self.result.nodes[right].displacement_m[2]
            )
            rolls_rad.append(dz_m / (ly - ry))

        front_roll_rad, rear_roll_rad = rolls_rad
        return front_roll_rad - rear_roll_rad


@dataclass(frozen=True, kw_only=True)
class TorsionalStiffness(BaseMetricator):
    """Calculate torsional stiffness from a pure nodal roll couple.

    Parameters
    ----------
    result : CaseResult
        Selected solved case with the applied loads and nodal displacements.
    front_nodes, rear_nodes : tuple of str
        Left and right node IDs for each measurement pair, in that order.
    """

    result: CaseResult
    front_nodes: tuple[str, str]
    rear_nodes: tuple[str, str]

    def calculate(self) -> float:
        """Divide the applied roll torque by measured relative twist.

        Returns
        -------
        float
            Positive stiffness in newton-meters per radian.

        Raises
        ------
        ValueError
            If the loads are not a pure nodal roll couple, a measurement
            pair is misaligned, or twist is near zero or opposes the torque.
        TypeError
            If the case includes a load applied directly to a member.
        KeyError
            If a measurement node is unknown.
        """
        torque_nm = _applied_roll_torque_nm(
            model=self.result.model, case=self.result.load_case
        )
        twist_rad = RelativeTwist(
            result=self.result, front_nodes=self.front_nodes, rear_nodes=self.rear_nodes
        ).calculate()
        if abs(twist_rad) <= _MIN_TWIST_RAD:
            raise ValueError(
                "relative twist is too small to recover torsional stiffness"
            )
        if (twist_rad > 0) != (torque_nm > 0):
            raise ValueError("relative twist opposes the applied torque")
        return torque_nm / twist_rad


def _applied_roll_torque_nm(*, model: BeamModel, case: LoadCase) -> float:
    """Find the net roll moment for a pure nodal force and moment couple.

    Parameters
    ----------
    model : BeamModel
        Frame supplying global force application points.
    case : LoadCase
        Nodal loads evaluated about the global origin.

    Returns
    -------
    float
        Signed applied moment about global X, in newton-meters.

    Raises
    ------
    ValueError
        If the case has gravity or a resultant other than a nonzero pure roll moment.
    TypeError
        If the case includes a load applied directly to a member.
    """
    if case.gravity_m_s2:
        raise ValueError("torsional stiffness requires a pure nodal roll couple")

    fx = fy = fz = mx = my = mz = 0.0
    for load in case.loads:
        if not isinstance(load, NodalLoad):
            raise TypeError("torsional stiffness requires loads applied to nodes")
        x, y, z = model.node(load.node_id).position_m
        px, py, pz = load.force_n
        tx, ty, tz = load.moment_nm
        fx += px
        fy += py
        fz += pz
        mx += y * pz - z * py + tx
        my += z * px - x * pz + ty
        mz += x * py - y * px + tz

    if not mx or any(abs(value) > 1e-9 for value in (fx, fy, fz, my, mz)):
        raise ValueError("torsional stiffness requires a pure nodal roll couple")
    return mx


def _sample_stress(*, member: BeamMember, sample: MemberSample) -> NominalStressSample:
    """Recover the nominal extreme-fiber stress for one tube section.

    Parameters
    ----------
    member : BeamMember
        Member supplying the section shape and material.
    sample : MemberSample
        Internal force and moment components at the evaluation position.

    Returns
    -------
    NominalStressSample
        Normal and torsional shear stresses and the equivalent stress.

    Raises
    ------
    TypeError
        If section shape is unsupported.
    """
    section = member.section
    properties = section.properties
    axial_n, _, _ = sample.force_n
    torque_nm, my_nm, mz_nm = sample.moment_nm
    stress_my = my_nm / properties.iy_m4
    stress_mz = mz_nm / properties.iz_m4

    if isinstance(section, RectangularTube):
        bending_pa = (
            abs(stress_my) * section.height_m + abs(stress_mz) * section.width_m
        ) / 2
        median_area_m2 = (section.width_m - section.thickness_m) * (
            section.height_m - section.thickness_m
        )
        shear_pa = abs(torque_nm) / (2 * median_area_m2 * section.thickness_m)
    elif isinstance(section, CircularTube):
        radius_m = section.outer_diameter_m / 2
        bending_pa = hypot(stress_my, stress_mz) * radius_m
        shear_pa = abs(torque_nm) * radius_m / properties.j_m4
    else:
        raise TypeError(f"no nominal stress formula for {type(section).__name__}")

    normal_pa = abs(axial_n) / properties.area_m2 + bending_pa
    equivalent_pa = hypot(normal_pa, 3**0.5 * shear_pa)
    strength_pa = member.material.yield_strength_pa
    return NominalStressSample(
        member_id=member.member_id,
        distance_from_start_m=sample.distance_from_start_m,
        normal_pa=normal_pa,
        torsional_shear_pa=shear_pa,
        equivalent_pa=equivalent_pa,
        yield_safety_factor=(
            strength_pa / equivalent_pa
            if strength_pa is not None and equivalent_pa
            else None
        ),
    )
