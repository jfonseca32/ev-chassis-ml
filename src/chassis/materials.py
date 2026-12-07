"""Isotropic linear elastic materials for beam analysis."""

from dataclasses import dataclass
from math import isfinite

from chassis._validation import require_positive_finite


@dataclass(frozen=True, kw_only=True, init=False)
class Material:
    """Store linear elastic material properties in SI units.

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
    shear_modulus_pa : float or None, optional
        Shear modulus in pascals. If omitted or None, calculate and store
        it using the isotropic relation E / (2 * (1 + nu)).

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
    yield_strength_pa: float | None
    shear_modulus_pa: float

    def __init__(
        self,
        *,
        name: str,
        youngs_modulus_pa: float,
        poissons_ratio: float,
        density_kg_m3: float,
        yield_strength_pa: float | None = None,
        shear_modulus_pa: float | None = None,
    ) -> None:
        """Validate and store material properties, deriving shear modulus if needed.

        Parameters
        ----------
        name : str
            Descriptive material name.
        youngs_modulus_pa, density_kg_m3 : float
            Young's modulus in pascals and density in kilograms per cubic meter.
        poissons_ratio : float
            Dimensionless Poisson's ratio.
        yield_strength_pa : float or None, optional
            Yield strength in pascals, if available.
        shear_modulus_pa : float or None, optional
            Shear modulus in pascals. None derives it from E and nu.

        Raises
        ------
        ValueError
            If a required physical property falls outside its valid range.
        """
        if not name.strip():
            raise ValueError("name must not be blank")
        if not isfinite(poissons_ratio) or not -1.0 < poissons_ratio < 0.5:
            raise ValueError("poissons_ratio must be finite and between -1 and 0.5")

        require_positive_finite(
            youngs_modulus_pa=youngs_modulus_pa,
            density_kg_m3=density_kg_m3,
        )
        if shear_modulus_pa is None:
            shear_modulus_pa = youngs_modulus_pa / (2.0 * (1.0 + poissons_ratio))
        require_positive_finite(shear_modulus_pa=shear_modulus_pa)

        if yield_strength_pa is not None:
            require_positive_finite(yield_strength_pa=yield_strength_pa)

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "youngs_modulus_pa", youngs_modulus_pa)
        object.__setattr__(self, "poissons_ratio", poissons_ratio)
        object.__setattr__(self, "density_kg_m3", density_kg_m3)
        object.__setattr__(self, "yield_strength_pa", yield_strength_pa)
        object.__setattr__(self, "shear_modulus_pa", shear_modulus_pa)
