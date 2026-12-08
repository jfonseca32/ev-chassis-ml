"""Check member moment plotting from solved beam samples."""

from dataclasses import replace
from typing import Literal
from unittest.mock import patch

import pytest
from matplotlib.figure import Figure
from numpy import asarray

from chassis.analysis.metrics import PeakMoment
from chassis.analysis.plots import PlotMemberMoment
from chassis.models.geometry import build_ladder
from chassis.solvers import solve_linear
from studies._fixtures import bending_simulation
from studies.ev_ladder_frame_bending_torsion import (
    BENDING_REGION_LOADS_N,
    FRONT_AXLE,
    REAR_AXLE,
    reference_ladder_geometry,
)
from tests._materials import TEST_STEEL


@pytest.mark.parametrize(("component", "index"), [("My", 1), ("Mz", 2)])
def test_plot_uses_requested_local_component_and_distances(
    component: Literal["My", "Mz"], index: int
) -> None:
    """Check the plotted data, units, and target axes.

    Parameters
    ----------
    component : str
        Local bending component requested for the plot.
    index : int
        Position of the component in the stored moment tuple.
    """
    model = build_ladder(geometry=reference_ladder_geometry(), material=TEST_STEEL)
    simulation = bending_simulation(
        model=model,
        front_axle=FRONT_AXLE,
        rear_axle=REAR_AXLE,
        region_loads_n=BENDING_REGION_LOADS_N,
    )
    result = solve_linear(replace(simulation, force_samples_per_member=5))
    case_name = simulation.cases[0].name
    member_id = "left-rail-4"
    samples = result.cases[case_name].members[member_id]
    ax = Figure().subplots()

    metric = PeakMoment(
        result=result.cases[case_name], member_id=member_id, component=component
    )
    peak = metric.calculate()
    with patch.object(PeakMoment, "calculate", side_effect=AssertionError):
        plot = PlotMemberMoment(
            result=result.cases[case_name],
            member_id=member_id,
            component=component,
            peak=peak,
        )
        plot.plot(ax=ax)
    (line,) = ax.lines

    assert line.axes is ax
    points = asarray(line.get_path().vertices)
    assert tuple(points[:, 0]) == pytest.approx(
        tuple(sample.distance_from_start_m for sample in samples)
    )
    assert tuple(points[:, 1]) == pytest.approx(
        tuple(sample.moment_nm[index] for sample in samples)
    )
    assert ax.get_xlabel() == "Distance from member start (m)"
    assert ax.get_ylabel() == f"{component} (N·m)"
    assert plot.peak is peak
    assert peak is max(samples, key=lambda sample: abs(sample.moment_nm[index]))
    (label,) = ax.texts
    assert label.get_text() == f"{peak.moment_nm[index]:.3g} N·m"
