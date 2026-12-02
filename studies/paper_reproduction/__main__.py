"""Run the paper-derived bending and torsion cases on the reference ladder."""

from math import hypot

from chassis.geometry import build_ladder
from chassis.metrics import FrameMass, NominalStress
from chassis.solvers import solve_linear
from studies.paper_reproduction import bending_simulation, torsion_simulation
from studies.reference_ladder import REFERENCE_STEEL, reference_ladder_geometry


def main() -> None:
    """Print the beam-model metrics used for comparison with the paper."""
    model = build_ladder(geometry=reference_ladder_geometry(), material=REFERENCE_STEEL)
    for simulation in (
        bending_simulation(model=model),
        torsion_simulation(model=model),
    ):
        result = solve_linear(simulation)
        for name, case in result.cases.items():
            displacement_mm = 1e3 * max(
                hypot(*node.displacement_m) for node in case.nodes.values()
            )
            stress_mpa = NominalStress(result=case).calculate().peak.equivalent_pa / 1e6
            print(
                f"{name}: {displacement_mm:.3f} mm peak total nodal displacement, {stress_mpa:.2f} MPa peak nominal stress"
            )
        print(f"Beam mass {FrameMass(result=result).calculate():.2f} kg")


if __name__ == "__main__":
    main()
