"""Finite-element solver adapters."""

from chassis.solvers.pynite import SolverError, UnstableModelError, solve_linear

__all__ = ["SolverError", "UnstableModelError", "solve_linear"]
