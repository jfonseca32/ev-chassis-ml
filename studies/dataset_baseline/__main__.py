"""Run the fixed-torque baseline on the reference ladder."""

from logging import INFO, basicConfig

from chassis.geometry import build_ladder
from chassis.solvers import solve_linear
from studies.dataset_baseline import fixed_torque_torsion
from studies.paper_reproduction import bending_simulation
from studies.reference_ladder import REFERENCE_STEEL, reference_ladder_geometry


def main() -> None:
    """Run both baseline fixtures on the shared reference ladder."""
    model = build_ladder(geometry=reference_ladder_geometry(), material=REFERENCE_STEEL)
    for simulation in (
        bending_simulation(model=model),
        fixed_torque_torsion(model=model),
    ):
        solve_linear(simulation)


if __name__ == "__main__":
    basicConfig(level=INFO, format="%(message)s")
    main()
