"""Verify construction of simulation requests."""

import pytest

from chassis.geometry import build_ladder
from chassis.loads import LoadCase
from chassis.simulation import Simulation
from studies import REFERENCE_STEEL, reference_ladder_geometry


class TestSimulation:
    """Check the inputs shared by every case in a simulation."""

    def test_rejects_duplicate_case_names(self) -> None:
        """Reject duplicate names that would overwrite results."""
        model = build_ladder(
            geometry=reference_ladder_geometry(), material=REFERENCE_STEEL
        )
        with pytest.raises(ValueError, match="unique case names"):
            Simulation(
                model=model,
                supports=(),
                cases=(LoadCase(name="service"), LoadCase(name="service")),
            )

    def test_rejects_fewer_than_two_force_samples(self) -> None:
        """Require enough regular samples to include both ends."""
        model = build_ladder(
            geometry=reference_ladder_geometry(), material=REFERENCE_STEEL
        )
        with pytest.raises(ValueError, match="at least two"):
            Simulation(
                model=model,
                supports=(),
                cases=(LoadCase(name="service"),),
                force_samples_per_member=1,
            )
