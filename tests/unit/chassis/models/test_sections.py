"""Unit tests for the chassis.models.sections module."""

from math import pi

import pytest

from chassis.models.sections import CircularTube, RectangularTube, SectionProperties


class TestRectangularTube:
    """Check rectangular tube calculations and dimension validation."""

    def test_matches_reference_values(self) -> None:
        """Check the area, bending inertias, and approximate J against hand calculations."""
        section = RectangularTube(
            width_m=0.060, height_m=0.100, thickness_m=0.004
        ).properties

        # Area and inertias from summing four wall rectangles with the
        # parallel-axis theorem. J from the median-line shear-flow approximation.
        assert section.area_m2 == pytest.approx(1.216e-3, rel=1e-12, abs=0)
        assert section.iy_m4 == pytest.approx(1.6256853333333333e-6, rel=1e-12, abs=0)
        assert section.iz_m4 == pytest.approx(7.220053333333333e-7, rel=1e-12, abs=0)
        assert section.j_m4 == pytest.approx(1.521125052631579e-6, rel=1e-12, abs=0)

    def test_swapping_width_and_height_swaps_bending_inertias(self) -> None:
        """Check that swapping the section dimensions exchanges the local inertias."""
        section = RectangularTube(
            width_m=0.060, height_m=0.100, thickness_m=0.004
        ).properties
        swapped = RectangularTube(
            width_m=0.100, height_m=0.060, thickness_m=0.004
        ).properties

        assert swapped.iy_m4 == pytest.approx(section.iz_m4, rel=1e-12, abs=0)
        assert swapped.iz_m4 == pytest.approx(section.iy_m4, rel=1e-12, abs=0)

    @pytest.mark.parametrize(
        ("width_m", "height_m", "thickness_m", "message"),
        [
            (0.0, 0.100, 0.004, "width_m"),
            (0.060, -0.100, 0.004, "height_m"),
            (0.060, 0.100, 0.0, "thickness_m"),
            (float("nan"), 0.100, 0.004, "width_m"),
            (0.060, 0.100, float("inf"), "thickness_m"),
            (0.060, 0.100, 0.030, "hollow interior"),
            (0.100, 0.060, 0.035, "hollow interior"),
        ],
    )
    def test_rejects_invalid_dimensions(
        self, width_m: float, height_m: float, thickness_m: float, message: str
    ) -> None:
        """Check that an invalid tube raises a ValueError identifying the problem.

        Parameters
        ----------
        width_m : float
            Outside width supplied to the calculation, in meters.
        height_m : float
            Outside height supplied to the calculation, in meters.
        thickness_m : float
            Wall thickness supplied to the calculation, in meters.
        message : str
            Expected substring of the exception message.
        """
        with pytest.raises(ValueError, match=message):
            RectangularTube(width_m=width_m, height_m=height_m, thickness_m=thickness_m)


class TestCircularTube:
    """Check annular section properties and dimension validation."""

    def test_matches_annulus_reference_values(self) -> None:
        """Check area, centroidal bending inertias, and the torsion constant."""
        section = CircularTube(outer_diameter_m=0.060, thickness_m=0.004).properties
        outer_radius_m, inner_radius_m = 0.030, 0.026
        area_m2 = pi * (outer_radius_m**2 - inner_radius_m**2)
        polar_inertia_m4 = pi * (outer_radius_m**4 - inner_radius_m**4) / 2

        assert section.area_m2 == pytest.approx(area_m2, rel=1e-12, abs=0)
        assert section.iy_m4 == pytest.approx(polar_inertia_m4 / 2, rel=1e-12, abs=0)
        assert section.iz_m4 == pytest.approx(polar_inertia_m4 / 2, rel=1e-12, abs=0)
        assert section.j_m4 == pytest.approx(polar_inertia_m4, rel=1e-12, abs=0)

    @pytest.mark.parametrize(
        ("outer_diameter_m", "thickness_m", "message"),
        [
            (0.0, 0.004, "outer_diameter_m"),
            (float("nan"), 0.004, "outer_diameter_m"),
            (0.060, -0.004, "thickness_m"),
            (0.060, float("inf"), "thickness_m"),
            (0.060, 0.030, "hollow interior"),
            (0.060, 0.031, "hollow interior"),
        ],
    )
    def test_rejects_invalid_dimensions(
        self, outer_diameter_m: float, thickness_m: float, message: str
    ) -> None:
        """Check that invalid dimensions raise a descriptive ValueError.

        Parameters
        ----------
        outer_diameter_m : float
            Outside diameter in meters.
        thickness_m : float
            Wall thickness in meters.
        message : str
            Expected substring of the error message.
        """
        with pytest.raises(ValueError, match=message):
            CircularTube(outer_diameter_m=outer_diameter_m, thickness_m=thickness_m)


class TestSectionProperties:
    """Check constructor validation for direct section properties."""

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("area_m2", 0.0),
            ("iy_m4", -1e-6),
            ("iz_m4", float("nan")),
            ("j_m4", 0.0),
            ("j_m4", float("inf")),
        ],
    )
    def test_rejects_invalid_values(self, name: str, value: float) -> None:
        """Check validation when section properties are supplied directly.

        Parameters
        ----------
        name : str
            Name of the property supplied with an invalid value.
        value : float
            Invalid value for that property.
        """
        values = {"area_m2": 1e-3, "iy_m4": 1e-6, "iz_m4": 1e-6, "j_m4": 1e-6}
        values[name] = value
        with pytest.raises(ValueError, match=name):
            SectionProperties(**values)
