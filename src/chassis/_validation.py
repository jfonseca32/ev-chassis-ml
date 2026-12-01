"""Shared construction checks for physical domain models."""

from math import isfinite


def require_positive_finite(**values: float) -> None:
    """Validate named physical values.

    Parameters
    ----------
    **values : float
        Values keyed by the field name to show in errors.

    Raises
    ------
    ValueError
        If a value is nonfinite or not strictly positive.
    """
    for name, value in values.items():
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
