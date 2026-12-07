"""Cross-section properties for chassis beam members."""

from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True, kw_only=True)
class SectionProperties:
    """Store the geometric properties needed by a beam solver.

    Attributes
    ----------
    area_m2 : float
        Cross-sectional area of material in square meters.
    iy_m4 : float
        Second moment of area about local y in meters to the fourth.
    iz_m4 : float
        Second moment of area about local z in meters to the fourth.
    j_m4 : float
        Saint-Venant torsion constant in meters to the fourth.

    Raises
    ------
    ValueError
        If any property is nonfinite or not strictly positive.
    """

    area_m2: float
    iy_m4: float
    iz_m4: float
    j_m4: float

    def __post_init__(self) -> None:
        """Validate section properties for a 3D beam member. Ensures all geometric properties are finite
        and strictly positive.

        Raises
        ------
        ValueError
            If any section property is nonfinite or not strictly positive.
        """
        _require_positive_finite(
            area_m2=self.area_m2,
            iy_m4=self.iy_m4,
            iz_m4=self.iz_m4,
            j_m4=self.j_m4,
        )


@dataclass(frozen=True, kw_only=True)
class RectangularTube:
    """Define a sharp-cornered rectangular tube with uniform walls.

    Parameters
    ----------
    width_m : float
        Outside width along local y, in meters.
    height_m : float
        Outside height along local z, in meters.
    thickness_m : float
        Uniform wall thickness, in meters.

    Attributes
    ----------
    properties : SectionProperties
        Area, local bending inertias, and approximate torsion constant,
        calculated at construction in SI units.

    Raises
    ------
    ValueError
        If any dimension is nonfinite or nonpositive, or if twice the wall
        thickness equals or exceeds either outside dimension.

    Notes
    -----
    J uses the closed-section thin-wall approximation, which assumes the
    wall is thin relative to the section dimensions.
    """

    width_m: float
    height_m: float
    thickness_m: float
    properties: SectionProperties = field(init=False)

    def __post_init__(self) -> None:
        """Validate tube dimensions and compute section properties.

        Ensures dimensions are finite, strictly positive, and form a valid
        hollow rectangular section before populating ``self.properties``.

        Raises
        ------
        ValueError
            If any dimension is nonfinite, not strictly positive, or if
            ``2 * thickness_m >= min(width_m, height_m)``.
        """
        width_m, height_m, thickness_m = self.width_m, self.height_m, self.thickness_m
        _require_positive_finite(
            width_m=width_m, height_m=height_m, thickness_m=thickness_m
        )
        if 2 * thickness_m >= min(width_m, height_m):
            raise ValueError("wall thickness must leave a hollow interior")

        inner_width = width_m - 2 * thickness_m
        inner_height = height_m - 2 * thickness_m
        median_width = width_m - thickness_m
        median_height = height_m - thickness_m
        median_area = median_width * median_height
        median_perimeter = 2 * (median_width + median_height)

        properties = SectionProperties(
            area_m2=width_m * height_m - inner_width * inner_height,
            iy_m4=(width_m * height_m**3 - inner_width * inner_height**3) / 12,
            iz_m4=(height_m * width_m**3 - inner_height * inner_width**3) / 12,
            j_m4=4 * median_area**2 * thickness_m / median_perimeter,
        )
        object.__setattr__(self, "properties", properties)


def _require_positive_finite(**values: float) -> None:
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
