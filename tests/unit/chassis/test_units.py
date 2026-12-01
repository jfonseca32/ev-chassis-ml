"""Unit tests for scalar engineering conversions."""

from math import pi

import pytest
from pint import DimensionalityError

from chassis.units import UNIT_REGISTRY, to_magnitude


@pytest.mark.parametrize(
    ("value", "source_unit", "target_unit", "expected"),
    [
        (86.0, "mm", "m", 0.086),
        (200_000.0, "MPa", "Pa", 200e9),
        (5.0, "kN*m", "N*m", 5_000.0),
        (180.0, "degree", "radian", pi),
        (180.0 / pi, "N*m/radian", "N*m/degree", 1.0),
        (1.0, "N*m/degree", "N*m/radian", 180.0 / pi),
    ],
)
def test_to_magnitude_converts_engineering_units(
    value: float, source_unit: str, target_unit: str, expected: float
) -> None:
    """Check conversion against independent engineering reference values.

    Parameters
    ----------
    value : float
        Input magnitude.
    source_unit : str
        Unit attached to the input.
    target_unit : str
        Unit requested from the converter.
    expected : float
        Reference magnitude in the target unit.
    """
    quantity = UNIT_REGISTRY.Quantity(value, source_unit)
    assert to_magnitude(quantity=quantity, unit=target_unit) == pytest.approx(expected)


def test_to_magnitude_rejects_incompatible_dimensions() -> None:
    """Check that a force cannot be converted to a length."""
    with pytest.raises(DimensionalityError):
        to_magnitude(quantity=UNIT_REGISTRY.Quantity(86.0, "N"), unit="m")
