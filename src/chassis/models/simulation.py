"""Inputs for a linear static beam simulation."""

from dataclasses import dataclass

from chassis.models.loads import LoadCase, Support
from chassis.models.model import BeamModel


@dataclass(frozen=True, kw_only=True)
class Simulation:
    """Specify a linear static run with independent cases under shared supports.

    Parameters
    ----------
    model : BeamModel
        Beam graph in global FLU coordinates.
    supports : tuple of Support
        Nodal motion restraints applied to every load case in the run.
        Use another simulation for a case with different restraints.
    cases : tuple of LoadCase
        At least one named load case. Each case is solved as specified and
        returned under its own name.
    force_samples_per_member : int, optional
        Number of equally spaced internal-force samples, including both
        member ends. Load boundaries are included as additional samples.

    Raises
    ------
    ValueError
        If no cases are provided, case names repeat, or a node has more
        than one support definition, or fewer than two samples are requested.
    TypeError
        If the sample count is not an integer.
    """

    model: BeamModel
    supports: tuple[Support, ...]
    cases: tuple[LoadCase, ...]
    force_samples_per_member: int = 11

    def __post_init__(self) -> None:
        """Validate the cases, supports, and requested result sampling."""
        supports = tuple(self.supports)
        cases = tuple(self.cases)
        if not cases or len({case.name for case in cases}) != len(cases):
            raise ValueError("simulation needs at least one case and unique case names")
        if len({support.node_id for support in supports}) != len(supports):
            raise ValueError("specify one support per node")
        if not isinstance(self.force_samples_per_member, int):
            raise TypeError("force_samples_per_member must be an integer")
        if self.force_samples_per_member < 2:
            raise ValueError("force_samples_per_member must be at least two")
        object.__setattr__(self, "supports", supports)
        object.__setattr__(self, "cases", cases)
