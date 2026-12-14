"""Check that the adapter preserves solver diagnostics on failure."""

import sys

import pytest
from Pynite import FEModel3D

from chassis.models.geometry import build_ladder
from chassis.models.loads import LoadCase
from chassis.models.simulation import Simulation
from chassis.solvers import SolverError, UnstableModelError, solve_linear
from studies.ev_ladder_frame_bending_torsion import reference_ladder_geometry
from tests._materials import TEST_STEEL


@pytest.mark.parametrize(
    ("backend_message", "error_type"),
    [
        ("Unstable node(s). See console output for details.", UnstableModelError),
        ("Sparse solver failed", SolverError),
    ],
)
def test_solver_errors_retain_printed_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    backend_message: str,
    error_type: type[SolverError],
) -> None:
    """Check the error type, printed details, and underlying exception.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to simulate a backend failure and its output.
    backend_message : str
        Message raised by the backend.
    error_type : type of SolverError
        Expected adapter exception class.
    """
    backend_error = ValueError(backend_message)

    def fail(self: FEModel3D, *, check_stability: bool) -> None:
        """Simulate output and failure from the backend analysis.

        Parameters
        ----------
        self : FEModel3D
            The assembled PyNite model.
        check_stability : bool
            Whether PyNite should check model stability.
        """
        print("Check front_left at DY")
        print("Stiffness check stopped", file=sys.stderr)
        raise backend_error

    monkeypatch.setattr(FEModel3D, "analyze_linear", fail)
    model = build_ladder(geometry=reference_ladder_geometry(), material=TEST_STEEL)
    simulation = Simulation(model=model, supports=(), cases=(LoadCase(name="service"),))

    with pytest.raises(error_type) as captured:
        solve_linear(simulation)

    error = captured.value
    assert type(error) is error_type
    assert error.__cause__ is backend_error
    assert error.solver_output == "Check front_left at DY\nStiffness check stopped\n"
    assert "service" in str(error)
    assert backend_message in str(error)
    assert error.solver_output.strip() in str(error)
