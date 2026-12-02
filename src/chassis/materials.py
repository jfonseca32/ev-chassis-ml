"""Isotropic linear elastic materials for beam analysis."""

from dataclasses import dataclass
from math import isfinite

from chassis._validation import require_positive_finite


@dataclass(frozen=True, kw_only=True)
class Material:
    """Store SI material inputs and derive the isotropic shear modulus.

    Parameters
    ----------
    name : str
        Descriptive material name.
    youngs_modulus_pa : float
        Young's modulus in pascals.
    poissons_ratio : float
        Dimensionless Poisson's ratio, strictly between -1 and 0.5.
    density_kg_m3 : float
        Mass density in kilograms per cubic meter.
    yield_strength_pa : float or None, optional
        Yield strength in pascals, when known. Linear elastic analysis can
        run without it. Yield-based safety factors require it.

    Raises
    ------
    ValueError
        If the name is blank, an input modulus, strength, or density is
        nonfinite or nonpositive, or Poisson's ratio is outside its range.
    """

    name: str
    youngs_modulus_pa: float
    poissons_ratio: float
    density_kg_m3: float
    yield_strength_pa: float | None = None

    def __post_init__(self) -> None:
        """Validate the material inputs and derived shear modulus.

        Raises
        ------
        ValueError
            If a required physical property falls outside its valid range.
        """
        if not self.name.strip():
            raise ValueError("name must not be blank")
        if not isfinite(self.poissons_ratio) or not -1.0 < self.poissons_ratio < 0.5:
            raise ValueError("poissons_ratio must be finite and between -1 and 0.5")

        require_positive_finite(
            youngs_modulus_pa=self.youngs_modulus_pa,
            density_kg_m3=self.density_kg_m3,
            shear_modulus_pa=self.shear_modulus_pa,
        )

        if self.yield_strength_pa is not None:
            require_positive_finite(yield_strength_pa=self.yield_strength_pa)

    @property
    def shear_modulus_pa(self) -> float:
        """Derive the shear modulus from the isotropic elastic relation.

        Returns
        -------
        float
            Shear modulus in pascals, given by E / (2 * (1 + nu)).
        """
        return self.youngs_modulus_pa / (2.0 * (1.0 + self.poissons_ratio))


# Fixed nominal inputs for reproducible solver benchmarks and examples
# Young's modulus reference: https://www.engineeringtoolbox.com/young-modulus-d_417.html
REFERENCE_STEEL = Material(
    name="Nominal steel",
    youngs_modulus_pa=200e9,
    poissons_ratio=0.30,
    density_kg_m3=7_850,
)
