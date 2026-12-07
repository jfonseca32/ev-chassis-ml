"""Run the paper-derived bending and torsion cases on the reference ladder."""

from logging import INFO, basicConfig

from chassis.geometry import build_ladder
from chassis.solvers import solve_linear
from studies.paper_reproduction import bending_simulation, torsion_simulation
from studies.reference_ladder import REFERENCE_STEEL, reference_ladder_geometry


def main() -> None:
    """Solve the paper reproduction cases."""
    model = build_ladder(geometry=reference_ladder_geometry(), material=REFERENCE_STEEL)
    for simulation in (
        bending_simulation(model=model),
        torsion_simulation(model=model),
    ):
        solve_linear(simulation)


if __name__ == "__main__":
    basicConfig(level=INFO, format="%(message)s")
    main()
