"""Run the standard fixtures and print a one-row ML table."""

from chassis.geometry import build_ladder
from chassis.solvers import solve_linear
from studies.dataset_baseline import fixed_torque_torsion
from studies.dataset_baseline.dataset import DatasetRow, to_dataframe
from studies.paper_reproduction import bending_simulation
from studies.reference_ladder import REFERENCE_STEEL, reference_ladder_geometry


def main() -> None:
    """Run both baseline fixtures on the shared reference ladder."""
    model = build_ladder(geometry=reference_ladder_geometry(), material=REFERENCE_STEEL)
    bending = solve_linear(bending_simulation(model=model))
    torsion = solve_linear(fixed_torque_torsion(model=model))
    row = DatasetRow.from_results(
        design_id="baseline", bending=bending, torsion=torsion
    )
    print(to_dataframe([row]).to_string(index=False))


if __name__ == "__main__":
    main()
