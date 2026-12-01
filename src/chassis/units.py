"""Shared Pint registry and scalar conversion for engineering inputs."""

from __future__ import annotations

from pint import Quantity, UnitRegistry

UNIT_REGISTRY = UnitRegistry()


def to_magnitude(quantity: Quantity[float], unit: str) -> float:
    """Convert a scalar quantity to an explicitly named unit.

    Parameters
    ----------
    quantity : pint.Quantity
        Scalar quantity with source units, normally from UNIT_REGISTRY.
    unit : str
        Target unit understood by Pint, such as "meter" or "pascal".

    Returns
    -------
    float
        Numeric magnitude in the requested unit.

    Raises
    ------
    pint.DimensionalityError
        If the source and target dimensions are incompatible.
    pint.UndefinedUnitError
        If the target unit is unknown.
    """
    return float(quantity.to(unit).magnitude)
