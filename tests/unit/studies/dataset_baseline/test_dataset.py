"""Check that solved study results become one validated row per design."""

import pytest

from chassis.geometry import build_ladder
from chassis.solvers import solve_linear
from studies import REFERENCE_STEEL, reference_ladder_geometry
from studies.dataset_baseline import fixed_torque_torsion
from studies.dataset_baseline.dataset import DatasetRow, to_dataframe
from studies.paper_reproduction import bending_simulation


def test_exports_the_features_and_targets_of_one_solved_design() -> None:
    """Preserve the reference geometry and the known baseline response."""
    real_geometry = reference_ladder_geometry()
    model = build_ladder(geometry=real_geometry, material=REFERENCE_STEEL)
    bending = solve_linear(bending_simulation(model=model))
    torsion = solve_linear(fixed_torque_torsion(model=model))

    row = DatasetRow.from_results(
        design_id="baseline", bending=bending, torsion=torsion
    )
    table = to_dataframe([row])

    assert table.shape == (1, len(DatasetRow.model_fields))
    assert tuple(table.columns) == tuple(DatasetRow.model_fields)
    assert table["design_id"].tolist() == ["baseline"]
    assert row.wheelbase_m == pytest.approx(real_geometry.wheelbase_m)
    assert row.overall_width_m == pytest.approx(real_geometry.overall_width_m)
    assert row.peak_vertical_deflection_m == pytest.approx(0.0010104, rel=1e-4)
    assert row.mass_kg == pytest.approx(272.291, rel=1e-4)
    assert row.torsional_stiffness_nm_per_rad > 0.0


def test_empty_dataframe_retains_the_schema() -> None:
    """Keep fixed column names when there are no solved designs."""
    table = to_dataframe([])
    assert table.empty
    assert tuple(table.columns) == tuple(DatasetRow.model_fields)
