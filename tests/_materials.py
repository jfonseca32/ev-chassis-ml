"""Nominal material inputs shared by beam and ladder tests."""

from chassis.models.materials import Material

TEST_STEEL = Material(
    name="Test steel",
    youngs_modulus_pa=200e9,
    poissons_ratio=0.30,
    density_kg_m3=7_850.0,
)
