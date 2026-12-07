"""Unit tests for solver-independent static input validation."""

import pytest

from chassis.loads import (
    LoadCase,
    MemberLineLoad,
    MemberPointLoad,
    NodalLoad,
    StaticAnalysis,
    Support,
)


class TestSupport:
    """Check support degree-of-freedom constraints."""

    def test_rejects_duplicate_restraints(self) -> None:
        """Reject redundant components at one node."""
        with pytest.raises(ValueError, match="distinct"):
            Support(node_id="root", restrained=("DX", "DX"))


class TestNodalLoad:
    """Check the inputs to nodal forces and moments."""

    def test_rejects_nonfinite_force(self) -> None:
        """Reject a missing or undefined force magnitude."""
        with pytest.raises(ValueError, match="force_n"):
            NodalLoad(node_id="tip", force_n=(0.0, float("nan"), 0.0))


class TestMemberPointLoad:
    """Check the local distance of a concentrated member load."""

    def test_accepts_load_at_member_start(self) -> None:
        """Accept a point load at zero distance from the start node."""
        load = MemberPointLoad(
            member_id="rail", distance_from_start_m=0.0, force_n=(0.0, 0.0, -100.0)
        )

        assert load.distance_from_start_m == 0.0

    @pytest.mark.parametrize("distance_m", [-0.1, float("nan"), float("inf")])
    def test_rejects_invalid_distance(self, distance_m: float) -> None:
        """Require a finite, nonnegative distance from the start node.

        Parameters
        ----------
        distance_m : float
            Invalid point-load distance in meters.
        """
        with pytest.raises(ValueError, match="distance_from_start_m"):
            MemberPointLoad(member_id="rail", distance_from_start_m=distance_m)


class TestMemberLineLoad:
    """Check that line loads have an interval with positive length."""

    def test_rejects_zero_length_interval(self) -> None:
        """Reject identical start and end stations."""
        with pytest.raises(ValueError, match="greater than"):
            MemberLineLoad(
                member_id="rail",
                start_m=0.5,
                end_m=0.5,
                start_force_n_per_m=(0.0, 0.0, -1.0),
                end_force_n_per_m=(0.0, 0.0, -1.0),
            )


class TestLoadCase:
    """Check validation of the loads applied together in one simulation."""

    def test_rejects_counting_self_weight_twice(self) -> None:
        """Reject applying gravity with loads already including member weight."""
        with pytest.raises(ValueError, match="counts member self-weight twice"):
            LoadCase(name="dead", gravity_m_s2=9.81, loads_include_member_weight=True)


class TestStaticAnalysis:
    """Check validation of independent cases under shared supports."""

    def test_rejects_duplicate_case_names(self) -> None:
        """Reject names that would overwrite a result."""
        with pytest.raises(ValueError, match="unique case names"):
            StaticAnalysis(
                supports=(),
                cases=(LoadCase(name="service"), LoadCase(name="service")),
            )
