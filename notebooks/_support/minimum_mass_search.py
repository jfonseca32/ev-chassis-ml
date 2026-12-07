"""Search tube dimensions for minimum mass and check the finalist in PyNite."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from chassis.models.materials import Material
from notebooks._support.ladder_responses import bare_frame_mass, direct_responses
from studies.ml.dataset import DIMENSIONS, TARGETS


@dataclass(frozen=True, kw_only=True)
class ScreeningLimits:
    """Illustrative constraints for the course optimization and its verification.

    Parameters
    ----------
    deflection_mm : float
        Maximum vertical bending deflection.
    stiffness_nm_per_deg : float
        Minimum torsional stiffness.
    yield_factor : float
        Minimum material yield strength divided by either nominal stress.
    """

    deflection_mm: float
    stiffness_nm_per_deg: float
    yield_factor: float

    def utilization(
        self, outcomes: NDArray[np.float64], yield_strength_mpa: float
    ) -> NDArray[np.float64]:
        """Express both predicted and verified responses as constraint ratios.

        Parameters
        ----------
        outcomes : ndarray
            Four responses in the shared training target order and units.
        yield_strength_mpa : float
            Material yield strength in MPa.

        Returns
        -------
        ndarray
            Constraint ratios in target order, with one as the allowed limit.
        """
        return np.array(
            [
                outcomes[0] / self.deflection_mm,
                outcomes[1] * self.yield_factor / yield_strength_mpa,
                self.stiffness_nm_per_deg / outcomes[2],
                outcomes[3] * self.yield_factor / yield_strength_mpa,
            ]
        )


class _BudgetSpent(Exception):
    """Signal that the common response-evaluation budget has been reached."""


def _dimensions(
    unit: NDArray[np.float64],
    *,
    package: tuple[float, float],
    minimum: NDArray[np.float64],
    maximum: NDArray[np.float64],
) -> dict[str, float]:
    """Convert normalized search variables into legal tube dimensions.

    Parameters
    ----------
    unit : ndarray
        Six normalized design variables in the unit interval.
    package : tuple of float
        Fixed wheelbase and outside frame width in meters.
    minimum, maximum : ndarray
        Requested lower and upper bounds for the six tube dimensions in meters.

    Returns
    -------
    dict
        Package dimensions and tube sections in meters. Each wall is at most
        10% of its tube's smaller outside dimension.
    """
    upper = maximum.copy()
    fraction = np.clip(unit, 0.0, 1.0)
    physical = minimum + (upper - minimum) * fraction
    upper[[2, 5]] = np.minimum(
        upper[[2, 5]],
        0.1 * np.minimum(physical[[0, 3]], physical[[1, 4]]),
    )
    physical[[2, 5]] = (
        minimum[[2, 5]] + (upper[[2, 5]] - minimum[[2, 5]]) * fraction[[2, 5]]
    )
    return dict(zip(DIMENSIONS, (*package, *map(float, physical)), strict=True))


def optimize_frame(
    *,
    method: str,
    evaluate: Callable[[dict[str, float]], NDArray[np.float64]],
    material: Material,
    limits: ScreeningLimits,
    package: tuple[float, float],
    tube_bounds_m: Sequence[tuple[float, float]],
    starts: Sequence[Sequence[float]],
    evaluation_budget: int,
    buffer: float = 1.0,
) -> dict[str, object]:
    """Search a single package, then re-solve its lightest feasible candidate.

    Parameters
    ----------
    method : str
        Name of the evaluator shown in the results.
    evaluate : callable
        Function mapping dimensions in meters to the four structural responses.
    material : Material
        Uniform material, with yield strength, used for mass and verification.
    limits : ScreeningLimits
        Physical limits used to screen and verify each proposal.
    package : tuple of float
        Fixed wheelbase and outside frame width in meters.
    tube_bounds_m : sequence of tuple of float
        Lower and upper bounds for the width, height, and wall thickness of
        the rails, followed by the same three bounds for the crossmembers.
    starts : sequence of sequence of float
        Starting designs in normalized coordinates using the same order as
        the tube bounds. Each starting design contains six values from 0 to 1.
    evaluation_budget : int
        Number of distinct response evaluations allowed during the search.
    buffer : float, optional
        Multiplicative factor applied to predicted utilization during search.

    Returns
    -------
    dict
        Search cost, tube dimensions, mass, predicted and verified responses,
        and the result of the independent PyNite verification when a candidate
        was found.
    """
    bounds = np.asarray(tube_bounds_m, dtype=float)
    if bounds.shape != (6, 2) or not np.all(np.isfinite(bounds) & (bounds > 0)):
        raise ValueError("provide six pairs of finite positive tube bounds")
    minimum, maximum = bounds.T
    if np.any(minimum > maximum) or np.any(
        minimum[[2, 5]] > 0.1 * np.minimum(minimum[[0, 3]], minimum[[1, 4]])
    ):
        raise ValueError(
            "tube bounds must be ordered and allow the minimum wall thickness"
        )
    initial_designs = np.asarray(starts, dtype=float)
    if initial_designs.shape != (len(starts), 6) or not np.all(
        (0 <= initial_designs) & (initial_designs <= 1)
    ):
        raise ValueError(
            "provide at least one starting design with six values in [0, 1]"
        )
    if evaluation_budget < len(initial_designs):
        raise ValueError("the budget must cover every common starting point")
    if material.yield_strength_pa is None:
        raise ValueError("the optimization requires a material yield strength")
    strength_mpa = material.yield_strength_pa / 1e6
    evaluated: dict[
        tuple[float, ...], tuple[dict[str, float], NDArray[np.float64]]
    ] = {}

    def mass(unit: NDArray[np.float64]) -> float:
        dimensions = _dimensions(
            unit, package=package, minimum=minimum, maximum=maximum
        )
        return bare_frame_mass(dimensions, material)

    def constraints(unit: NDArray[np.float64]) -> NDArray[np.float64]:
        key = tuple(map(float, unit))
        if key not in evaluated:
            if len(evaluated) >= evaluation_budget:
                raise _BudgetSpent
            dimensions = _dimensions(
                unit, package=package, minimum=minimum, maximum=maximum
            )
            evaluated[key] = (dimensions, evaluate(dimensions))
        return 1.0 - buffer * limits.utilization(evaluated[key][1], strength_mpa)

    start = perf_counter()
    # Give both evaluators every common starting design before a search can
    # spend the entire budget on improvements from the first starting point.
    for initial in initial_designs:
        constraints(initial)
    for initial in initial_designs:
        try:
            minimize(
                mass,
                initial,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * len(initial),
                constraints={"type": "ineq", "fun": constraints},
                options={"maxiter": 45, "ftol": 1e-7},
            )
        except _BudgetSpent:
            break
    elapsed = perf_counter() - start

    # Include feasible intermediate points when the evaluation budget cuts off SLSQP.
    feasible = [
        (dimensions, predicted)
        for dimensions, predicted in evaluated.values()
        if np.max(limits.utilization(predicted, strength_mpa)) * buffer <= 1.0 + 1e-7
    ]
    result: dict[str, object] = {
        "method": method,
        "material": material.name,
        "evaluation_budget": evaluation_budget,
        "evaluations": len(evaluated),
        "search_time_s": elapsed,
        "search_buffer": buffer,
        "found_candidate": bool(feasible),
    }
    if not feasible:
        return result

    dimensions, predicted = min(
        feasible, key=lambda row: bare_frame_mass(row[0], material)
    )
    verify_started = perf_counter()
    verified = direct_responses(dimensions, material)
    verification_elapsed = perf_counter() - verify_started
    actual_util = float(np.max(limits.utilization(verified, strength_mpa)))
    return {
        **result,
        **dimensions,
        "mass_kg": bare_frame_mass(dimensions, material),
        "predicted_utilization": float(
            np.max(limits.utilization(predicted, strength_mpa))
        ),
        "verified_utilization": actual_util,
        "verified_pass": actual_util <= 1.0,
        "verification_time_s": verification_elapsed,
        **{
            f"predicted_{target}": value
            for target, value in zip(TARGETS, predicted, strict=True)
        },
        **{
            f"verified_{target}": value
            for target, value in zip(TARGETS, verified, strict=True)
        },
    }
