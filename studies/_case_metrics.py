"""Select engineering metrics for the ladder-frame case tables."""

from math import hypot

from chassis.analysis.metrics import (
    NominalStress,
    PeakVerticalDeflection,
    RelativeTwist,
    TorsionalStiffness,
)
from chassis.results import CaseResult
from chassis.results.export import CaseRow


def case_responses(case: CaseResult) -> CaseRow:
    """Select common displacement, stress, and yield metrics for bending and torsion cases.

    Parameters
    ----------
    case : CaseResult
        Solved bending or torsion case.

    Returns
    -------
    dict
        Peak nodal displacement magnitudes, nominal equivalent stress, and
        the minimum yield safety factor when available.
    """
    # Export vertical magnitude
    # Peak node and signed displacement are still available from the underlying metric when inspecting a case
    _, vertical_m = PeakVerticalDeflection(result=case).calculate()
    stress = NominalStress(result=case).calculate()
    governing = stress.governing_yield

    # Leave the yield margin blank for cases without enough strength data
    return {
        "peak_vertical_displacement_m": abs(vertical_m),
        "peak_total_displacement_m": max(
            hypot(*node.displacement_m) for node in case.nodes.values()
        ),
        "peak_nominal_stress_pa": stress.peak.equivalent_pa,
        "min_yield_safety_factor": governing.yield_safety_factor if governing else None,
    }


def torsion_responses(
    case: CaseResult, *, front_axle: tuple[str, str], rear_axle: tuple[str, str]
) -> CaseRow:
    """Select common responses and the relative axle twist and stiffness metrics for torsion cases.

    Parameters
    ----------
    case : CaseResult
        Ladder case loaded by a pure nodal roll couple.
    front_axle, rear_axle : tuple of str
        Left and right node IDs for each axle, in that order.

    Returns
    -------
    dict
        Common responses, relative axle twist and roll stiffness in SI units.
    """
    # Front roll is measured relative to rear roll across the named axles
    return {
        **case_responses(case),
        "relative_twist_rad": RelativeTwist(
            result=case,
            front_nodes=front_axle,
            rear_nodes=rear_axle,
        ).calculate(),
        "torsional_stiffness_nm_per_rad": TorsionalStiffness(
            result=case,
            front_nodes=front_axle,
            rear_nodes=rear_axle,
        ).calculate(),
    }
