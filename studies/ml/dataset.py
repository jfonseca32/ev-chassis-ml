"""Join the PyNite case tables and assign designs to training and evaluation.

Each design appears once after bending and torsion are joined by model ID.
The split keeps complete material grades or identical geometries together,
so related designs stay in the same partition.
"""

from hashlib import file_digest
from json import loads
from pathlib import Path
from typing import Literal

import numpy as np
from pandas import DataFrame, Series, read_csv

DIMENSIONS = (
    "wheelbase_m",
    "overall_width_m",
    "rail_width_m",
    "rail_height_m",
    "rail_thickness_m",
    "crossmember_width_m",
    "crossmember_height_m",
    "crossmember_thickness_m",
)
FEATURES = (*DIMENSIONS, "youngs_modulus_pa", "shear_modulus_pa", "poissons_ratio")
TARGETS = (
    "bending_deflection_mm",
    "bending_stress_mpa",
    "torsional_stiffness_nm_per_deg",
    "torsion_stress_mpa",
)
PROVENANCE = ("family", "name", "standard", "material_id")
# Both case tables must agree on these values for every model ID.
SHARED_COLUMNS = (*FEATURES, *PROVENANCE, "yield_strength_pa")
CASE_COLUMNS = {
    "static_bending": ("peak_vertical_displacement_m", "peak_nominal_stress_pa"),
    "fixed_torque_torsion": (
        "torsional_stiffness_nm_per_rad",
        "peak_nominal_stress_pa",
    ),
}
# Target units are mm, MPa, N·m/deg, and MPa in this order.
TARGET_CONVERSIONS = (1e3, 1e-6, np.pi / 180, 1e-6)


def load_dataset(directory: Path) -> tuple[DataFrame, dict[str, str]]:
    """Read the case tables and return one row per chassis design.

    Validate the export schema, case names, and model IDs against the run
    manifest. Check that the cases share the same input values before taking
    the target columns from each case.

    Parameters
    ----------
    directory : Path
        Sweep output directory with the two case CSVs and run manifest.

    Returns
    -------
    tuple of DataFrame and dict
        Model inputs, source material identifiers, and four response targets
        in reporting units. The second item contains the SHA-256 hashes of
        both CSVs and the manifest for reproducing the training run.

    Raises
    ------
    ValueError
        If the schema, run identity, model pairs, or required values are invalid.
    """
    manifest_path = directory / "manifest.json"
    manifest = loads(manifest_path.read_text())
    if (
        manifest["schema_version"] != 2
        or manifest["topology"] != "five_crossmember_reference_ladder"
        or manifest["torque_nm"] != 5_000.0
        or set(manifest["case_tables"]) != set(CASE_COLUMNS)
    ):
        raise ValueError("expected schema 2 with the reference ladder and fixed torque")

    # Sort each table by model ID so the shared input check also checks row pairing.
    files = [manifest_path]
    case_frames: list[DataFrame] = []
    for case, target_columns in CASE_COLUMNS.items():
        path = directory / manifest["case_tables"][case]
        files.append(path)
        identity = ("model_id", "simulation_id", "case_name", "config_hash")

        table = read_csv(
            path,
            usecols=[*identity, *SHARED_COLUMNS, *target_columns],
            keep_default_na=False,
            dtype={key: str for key in (*identity, *PROVENANCE)},
        )

        if (
            table.empty
            or len(table) != manifest["completed"]
            or not np.all(np.asarray(table["case_name"]) == case)
            or not np.all(np.asarray(table["config_hash"]) == manifest["config_hash"])
            or any(
                table[key].eq("").any() or not table[key].is_unique
                for key in ("model_id", "simulation_id")
            )
        ):
            raise ValueError(
                f"unexpected identities or case configuration in {path.name}"
            )

        case_frames.append(table.set_index("model_id").sort_index())

    bending, torsion = case_frames
    if not bending[list(SHARED_COLUMNS)].equals(torsion[list(SHARED_COLUMNS)]):
        raise ValueError("bending and torsion tables must have matching model inputs")
    if set(bending["simulation_id"]) & set(torsion["simulation_id"]):
        raise ValueError("bending and torsion must have separate simulation IDs")

    frame = DataFrame(bending[list(SHARED_COLUMNS)].copy())
    for target, case_frame, column, factor in zip(
        TARGETS,
        (bending, bending, torsion, torsion),
        (*CASE_COLUMNS["static_bending"], *CASE_COLUMNS["fixed_torque_torsion"]),
        TARGET_CONVERSIONS,
        strict=True,
    ):
        frame[target] = case_frame[column].astype(float) * factor

    # Log-space regressors require positive targets and dimensional quantities.
    positive_columns = [
        *DIMENSIONS,
        "youngs_modulus_pa",
        "shear_modulus_pa",
        "yield_strength_pa",
        *TARGETS,
    ]
    positive = np.asarray(frame[positive_columns], dtype=float)
    poisson = np.asarray(frame["poissons_ratio"], dtype=float)
    if (
        not np.isfinite(positive).all()
        or (positive <= 0).any()
        or not np.isfinite(poisson).all()
        or ((poisson <= -1) | (poisson >= 0.5)).any()
    ):
        raise ValueError("features and targets contain invalid numeric values")
    if not np.isin(np.asarray(frame["family"]), ("steel", "aluminum")).all():
        raise ValueError("expected steel or aluminum for every design")

    fingerprints: dict[str, str] = {}
    for path in files:
        with path.open("rb") as stream:
            fingerprints[path.name] = file_digest(stream, "sha256").hexdigest()

    return frame, fingerprints


def assign_splits(
    frame: DataFrame,
    *,
    strategy: Literal["grade", "model"],
    seed: int,
    calibration_fraction: float,
    test_fraction: float,
) -> DataFrame:
    """Reserve complete groups of designs for calibration and testing.

    The geometry split asks how the model performs on new geometries in the
    sampled design space. The grade split asks how it performs on material
    grades held out of development. In either case, the two responses for
    a design already share one row and receive one assignment.

    Parameters
    ----------
    frame : DataFrame
        Training rows indexed by model ID.
    strategy : {"grade", "model"}
        Hold out material grades by family, or hold out random geometry groups.
    seed : int
        Random seed for ordering the groups.
    calibration_fraction, test_fraction : float
        Approximate fractions of groups assigned to calibration and test.

    Returns
    -------
    DataFrame
        One row per model ID with its partition and the group identifier used
        to keep related designs together during cross-validation.

    Raises
    ------
    ValueError
        If proportions are invalid, a group cannot stay together, or there
        are too few groups to populate the requested partitions.
    """
    if (
        seed < 0
        or not 0 < calibration_fraction < 1
        or not 0 < test_fraction < 1
        or calibration_fraction + test_fraction >= 1
    ):
        raise ValueError(
            "use a nonnegative seed and positive split fractions summing to less than one"
        )

    # Identical dimension rows get the same geometry ID even if their materials differ.
    _, geometry_positions = np.unique(
        np.asarray(frame[list(DIMENSIONS)], dtype=float),
        axis=0,
        return_inverse=True,
    )
    geometry = geometry_positions.ravel().astype(str)
    family = np.asarray(frame["family"], dtype=str)

    rng = np.random.default_rng(seed)
    if strategy == "grade":
        # Keep a material grade together across all its sampled geometries.
        grade_fields = np.asarray(frame[["family", "standard", "name"]], dtype=str)
        group = np.asarray(
            [
                "|".join(field.strip().casefold() for field in row)
                for row in grade_fields
            ]
        )
        strata = family
    elif strategy == "model":
        # Keep a geometry together across its assigned materials.
        group = geometry
        # Paired geometries spanning both families use a common stratum.
        strata = np.asarray(Series(family).groupby(geometry).transform("min"))
    else:
        raise ValueError(f"unknown split strategy: {strategy!r}")

    split = Series("development", index=frame.index, name="split")
    for material_family in np.unique(strata):
        # Assign whole groups within each family. Row counts can therefore
        # differ from the requested group fractions.
        in_family = strata == material_family
        groups = rng.permutation(np.unique(group[in_family]))

        n_calibration = max(1, round(len(groups) * calibration_fraction))
        n_test = max(1, round(len(groups) * test_fraction))

        if n_calibration + n_test >= len(groups):
            raise ValueError(
                f"too few {material_family} groups for the requested fractions"
            )

        split.loc[in_family & np.isin(group, groups[:n_test])] = "test"
        in_calibration = np.isin(group, groups[n_test : n_test + n_calibration])
        split.loc[in_family & in_calibration] = "calibration"

    if np.any(np.asarray(split.groupby(geometry).nunique()) > 1):
        raise ValueError(
            "grade split separates repeated geometries. Use the model split."
        )

    return DataFrame({"split": split, "group_id": group})
