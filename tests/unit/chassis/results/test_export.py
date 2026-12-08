"""Verify export identities with synthetic results."""

from pathlib import Path

from pandas import read_csv, read_parquet

from chassis.models.geometry import build_ladder
from chassis.results import CaseResult, LinearResult
from chassis.results.export import case_rows, write_case_table
from studies._fixtures import bending_simulation, torsion_simulation
from studies.ev_ladder_frame_bending_torsion import (
    BENDING_REGION_LOADS_N,
    FRONT_AXLE,
    REAR_AXLE,
    reference_ladder_geometry,
)
from tests._materials import TEST_STEEL


def test_case_tables_share_model_identity(tmp_path: Path) -> None:
    """Keep the model ID stable across fixtures with different selected metrics.

    Parameters
    ----------
    tmp_path : Path
        Temporary destination for synthetic CSV and Parquet fixtures.
    """
    model = build_ladder(geometry=reference_ladder_geometry(), material=TEST_STEEL)
    simulations = [
        bending_simulation(
            model=model,
            front_axle=FRONT_AXLE,
            rear_axle=REAR_AXLE,
            region_loads_n=BENDING_REGION_LOADS_N,
        ),
        torsion_simulation(
            model=model,
            front_axle=FRONT_AXLE,
            rear_axle=REAR_AXLE,
            name="torsion",
            force_per_side_n=1000.0,
        ),
    ]
    rows = []
    for simulation in simulations:
        load_case = simulation.cases[0]
        case = CaseResult(model=model, load_case=load_case, nodes={}, members={})
        result = LinearResult(
            simulation=simulation,
            cases={load_case.name: case},
            solver_version="test",
            elapsed_s=0.0,
        )
        rows.extend(
            case_rows(
                result,
                inputs={"material": TEST_STEEL.name},
                metrics=lambda case: {"gravity_m_s2": case.load_case.gravity_m_s2},
            )
        )

    assert rows[0]["model_id"] == rows[1]["model_id"]
    assert rows[0]["simulation_id"] != rows[1]["simulation_id"]
    assert rows[0]["case_name"] == "static_bending"
    assert rows[1]["case_name"] == "torsion"
    assert rows[0]["gravity_m_s2"] == 0.0

    csv = tmp_path / "bending.csv"
    parquet = tmp_path / "torsion.parquet"
    write_case_table(rows[:1], csv)
    write_case_table(rows[1:], parquet)
    assert read_csv(csv).to_dict("records") == rows[:1]
    assert read_parquet(parquet).to_dict("records") == rows[1:]
