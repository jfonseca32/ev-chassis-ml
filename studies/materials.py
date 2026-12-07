"""Read the pinned source CSV and write the curated catalog and rejection log."""

from argparse import ArgumentParser
from collections import Counter
from csv import DictReader, DictWriter
from hashlib import sha256
from json import dumps
from pathlib import Path
from typing import Literal
from urllib.request import urlopen

from pydantic import BaseModel, ConfigDict, PositiveFloat

from chassis.models.materials import Material
from chassis.units import UNIT_REGISTRY, to_magnitude

# Pin the revision and expected bytes so the same records can be curated later.
SOURCE_REVISION = "3eed7a5ba6618c418f4231724b2aec3225fc7fe5"
SOURCE_SHA256 = "14c0b5ef03dd27e2c0b8ac0108de38e717805341d406da8293aaf21e2a91048c"
SOURCE_URL = (
    "https://raw.githubusercontent.com/purushottamnawale/"
    f"material-selection-using-machine-learning/{SOURCE_REVISION}/Data.csv"
)
RAW_PATH = Path("data/raw/nawale-materials.csv")
CATALOG_PATH = Path("data/processed/materials.csv")
MAX_SHEAR_RELATIVE_ERROR = 0.10
_MATERIAL_COLUMNS = {
    "ID",
    "Material",
    "Std",
    "Heat treatment",
    "E",
    "G",
    "mu",
    "Ro",
    "Sy",
    "Su",
}


class CatalogEntry(BaseModel):
    """Store a curated material record and its source provenance.

    Parameters
    ----------
    material_id : str
        Identifier in the original catalog.
    name : str
        Material designation in the original catalog.
    standard : str
        Source standard or classification, when reported.
    heat_treatment : str
        Source treatment or condition, when reported.
    family : {"steel", "aluminum"}
        Material group used for sampling.
    source_row : int
        One-based CSV row number, including the header.
    youngs_modulus_pa : float
        Young's modulus in pascals.
    shear_modulus_pa : float
        Effective isotropic shear modulus in pascals used by the solver.
    reported_shear_modulus_pa : float
        Source shear modulus converted to pascals.
    shear_relative_error : float
        Absolute discrepancy in shear modulus divided by the effective value.
    poissons_ratio : float
        Dimensionless Poisson's ratio.
    density_kg_m3 : float
        Mass density in kilograms per cubic meter.
    yield_strength_pa : float
        Yield strength in pascals.
    ultimate_strength_pa : float
        Ultimate tensile strength in pascals.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    material_id: str
    name: str
    standard: str
    heat_treatment: str
    family: Literal["steel", "aluminum"]
    source_row: int
    youngs_modulus_pa: PositiveFloat
    shear_modulus_pa: PositiveFloat
    reported_shear_modulus_pa: PositiveFloat
    shear_relative_error: float
    poissons_ratio: float
    density_kg_m3: PositiveFloat
    yield_strength_pa: PositiveFloat
    ultimate_strength_pa: PositiveFloat

    def to_material(self) -> Material:
        """Construct the SI material supplied to the beam solver.

        Returns
        -------
        Material
            Elastic model using the normalized isotropic shear modulus.
        """
        return Material(
            name=self.name,
            youngs_modulus_pa=self.youngs_modulus_pa,
            shear_modulus_pa=self.shear_modulus_pa,
            poissons_ratio=self.poissons_ratio,
            density_kg_m3=self.density_kg_m3,
            yield_strength_pa=self.yield_strength_pa,
        )


def _parse_material(row: dict[str, str], source_row: int) -> CatalogEntry:
    """Normalize one source record, or explain why it is outside the catalog.

    Parameters
    ----------
    row : dict of str to str
        Source CSV fields.
    source_row : int
        One-based source row number, including the header.

    Returns
    -------
    CatalogEntry
        Validated record with Pa and kg/m³ units.

    Raises
    ------
    ValueError
        If the family, numeric values, or elastic properties are unsuitable.
    """
    # Normalize the material name and extract the family
    name = row["Material"].strip()
    material_id = row["ID"].strip()
    standard = row["Std"].strip()
    heat_treatment = row["Heat treatment"].strip()
    normalized = name.casefold()

    # Use the source designation to restrict the sweep to the two study families
    if "steel" in normalized:
        family = "steel"
    elif normalized.startswith(("aluminum alloy ", "aluminium alloy ")):
        family = "aluminum"
    else:
        raise ValueError("outside the screened steel and aluminum alloy families")
    if not material_id:
        raise ValueError("missing source material ID")

    # A qualified source value, such as "280 max", does not give a point value
    properties: dict[str, float] = {}
    for column in ("E", "G", "mu", "Ro", "Sy", "Su"):
        raw = row[column].strip()
        try:
            properties[column] = float(raw)
        except ValueError as error:
            raise ValueError(f"{column} is missing or qualified: {raw!r}") from error

    # The source moduli and strengths are in MPa
    # Material derives isotropic G from E and Poisson's ratio for use in the beam solver
    mpa = UNIT_REGISTRY.MPa
    material = Material(
        name=name,
        youngs_modulus_pa=to_magnitude(properties["E"] * mpa, "pascal"),
        poissons_ratio=properties["mu"],
        density_kg_m3=properties["Ro"],
        yield_strength_pa=to_magnitude(properties["Sy"] * mpa, "pascal"),
    )  # Convert to pascals for the solver

    reported_g = to_magnitude(properties["G"] * mpa, "pascal")
    ultimate_pa = to_magnitude(properties["Su"] * mpa, "pascal")
    yield_pa = to_magnitude(properties["Sy"] * mpa, "pascal")
    if ultimate_pa < yield_pa:
        raise ValueError("reported ultimate strength is below yield strength")

    # Keep the reported G for provenance and screen it against the solver value
    relative_error = (
        abs(reported_g - material.shear_modulus_pa) / material.shear_modulus_pa
    )
    if relative_error > MAX_SHEAR_RELATIVE_ERROR:
        raise ValueError(f"reported G differs from isotropic G by {relative_error:.1%}")

    return CatalogEntry(
        material_id=material_id,
        name=name,
        standard=standard,
        heat_treatment=heat_treatment,
        family=family,
        source_row=source_row,
        youngs_modulus_pa=material.youngs_modulus_pa,
        shear_modulus_pa=material.shear_modulus_pa,
        reported_shear_modulus_pa=reported_g,
        shear_relative_error=relative_error,
        poissons_ratio=material.poissons_ratio,
        density_kg_m3=material.density_kg_m3,
        yield_strength_pa=yield_pa,
        ultimate_strength_pa=ultimate_pa,
    )


def curate_materials(source: Path, output: Path) -> dict[str, object]:
    """Write a reproducible material catalog and rejection log.

    Parameters
    ----------
    source : Path
        Location of the pinned raw CSV.
    output : Path
        Destination for the curated CSV. Rejections and provenance are stored
        alongside it.

    Returns
    -------
    dict of str to object
        Input fingerprint and counts for the written catalog.

    Raises
    ------
    ValueError
        If the raw file differs from the pinned source or contains no usable rows.
    """
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"unexpected SHA-256 for {source}: {digest}")

    # Keep track of accepted and rejected records, and screen for duplicates
    admitted: list[CatalogEntry] = []
    rejected: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    with source.open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        reader = DictReader(stream)
        if not _MATERIAL_COLUMNS <= set(reader.fieldnames or ()):
            raise ValueError("incomplete source material columns")

        for source_row, row in enumerate(reader, start=2):
            try:
                entry = _parse_material(row, source_row)
                # A duplicate grade has identical effective properties
                # A treatment with a distinct yield or ultimate strength stays a separate entry
                key = (
                    entry.family,
                    entry.name.casefold(),
                    entry.standard.casefold(),
                    entry.youngs_modulus_pa,
                    entry.poissons_ratio,
                    entry.density_kg_m3,
                    entry.yield_strength_pa,
                    entry.ultimate_strength_pa,
                )
                if key in seen:
                    raise ValueError(
                        "duplicate grade with identical effective properties"
                    )
                seen.add(key)
                admitted.append(entry)
            except ValueError as error:
                # Keep the raw row number so exclusions can be audited later
                rejected.append(
                    {
                        "source_row": source_row,
                        "material_id": row["ID"],
                        "name": row["Material"],
                        "reason": str(error),
                    }
                )

    if not admitted:
        raise ValueError("source produced no usable materials")

    # Save accepted records, rejection reasons, and both file fingerprints
    output.parent.mkdir(parents=True, exist_ok=True)

    # Write accepted records to the curated catalog CSV
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = DictWriter(stream, fieldnames=list(CatalogEntry.model_fields))
        writer.writeheader()
        writer.writerows(entry.model_dump() for entry in admitted)

    # Write rejected records to a separate CSV for auditing
    with output.with_suffix(".rejected.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = DictWriter(
            stream,
            fieldnames=["source_row", "material_id", "name", "reason"],
        )
        writer.writeheader()
        writer.writerows(rejected)

    manifest: dict[str, object] = {
        "source_url": SOURCE_URL,
        "source_revision": SOURCE_REVISION,
        "source_sha256": digest,
        "catalog_sha256": sha256(output.read_bytes()).hexdigest(),
        "max_shear_relative_error": MAX_SHEAR_RELATIVE_ERROR,
        "admitted": len(admitted),
        "rejected": len(rejected),
        "families": dict(Counter(entry.family for entry in admitted)),
    }  # Write the manifest to a JSON file
    output.with_suffix(".manifest.json").write_text(dumps(manifest, indent=2) + "\n")

    return manifest


def main() -> None:
    """Fetch the pinned CSV when needed and write its curated catalog."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=CATALOG_PATH)
    args = parser.parse_args()
    source: Path = args.source

    # Reuse a local copy when available. The curation step verifies either input.
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE_URL, timeout=30) as response:
            payload = response.read()
        if sha256(payload).hexdigest() != SOURCE_SHA256:
            raise ValueError("download did not match the pinned material CSV")
        source.write_bytes(payload)

    manifest = curate_materials(source, args.output)
    print(
        f"Saved {manifest['admitted']} materials to {args.output} ({manifest['rejected']} excluded)"
    )


if __name__ == "__main__":
    main()
