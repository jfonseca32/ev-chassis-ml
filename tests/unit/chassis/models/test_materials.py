"""Unit tests for isotropic beam materials."""

from dataclasses import replace

import pytest

from chassis.models.materials import Material
from tests._materials import TEST_STEEL


class TestMaterial:
    """Check the isotropic relation and construction constraints."""

    def test_derives_shear_modulus_and_accepts_yield_strength(self) -> None:
        """Check a material with known shear modulus and yield strength."""
        material = Material(
            name="Elastic steel fixture",
            youngs_modulus_pa=210e9,
            poissons_ratio=0.25,
            density_kg_m3=7_850,
            yield_strength_pa=250e6,
        )

        assert material.shear_modulus_pa == pytest.approx(84e9)
        assert material.yield_strength_pa == 250e6

    def test_accepts_an_explicit_shear_modulus(self) -> None:
        """Store the supplied modulus even when E and nu give another value."""
        material = Material(
            name="Steel with measured shear modulus",
            youngs_modulus_pa=210e9,
            poissons_ratio=0.25,
            density_kg_m3=7_850,
            shear_modulus_pa=80e9,
        )

        assert material.shear_modulus_pa == 80e9

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("name", " "),
            ("youngs_modulus_pa", 0.0),
            ("youngs_modulus_pa", float("inf")),
            ("density_kg_m3", -1.0),
            ("poissons_ratio", -1.0),
            ("poissons_ratio", 0.5),
            ("poissons_ratio", float("nan")),
            ("yield_strength_pa", 0.0),
            ("shear_modulus_pa", 0.0),
            ("shear_modulus_pa", float("inf")),
        ],
    )
    def test_rejects_invalid_fields(self, name: str, value: float | str) -> None:
        """Check that replacing a field with an invalid value raises an error.

        Parameters
        ----------
        name : str
            Material field to replace.
        value : float or str
            Invalid value for that field.
        """
        with pytest.raises(ValueError, match=name):
            replace(TEST_STEEL, **{name: value})
