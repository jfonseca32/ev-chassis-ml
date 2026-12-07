"""Generate the course EV ladder-frame bending and torsion dataset."""

from argparse import ArgumentParser
from contextlib import closing
from csv import DictReader
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
from itertools import cycle, islice
from json import dumps, loads
from pathlib import Path
from random import Random
from sqlite3 import connect
from tempfile import TemporaryDirectory
from time import perf_counter

from pandas import DataFrame
from scipy.stats import qmc

from chassis.analysis.metrics import FrameMass
from chassis.models.geometry import build_ladder
from chassis.models.sections import RectangularTube
from chassis.results.export import CaseRow, case_rows, write_case_table
from chassis.solvers import SolverError, solve_linear
from studies._case_metrics import case_responses, torsion_responses
from studies._fixtures import bending_simulation, torsion_simulation
from studies.materials import CATALOG_PATH, CatalogEntry
from studies.reference_ladder import reference_ladder_geometry

# Sample section width and height before thickness. Those dimensions set each
# tube's admissible wall thickness within the nominal bounds below.
BOUNDS_M = {
    "wheelbase_m": (1.8, 3.0),
    "overall_width_m": (1.2, 1.8),
    "rail_width_m": (0.050, 0.140),
    "rail_height_m": (0.075, 0.200),
    "rail_thickness_m": (0.003, 0.012),
    "crossmember_width_m": (0.040, 0.100),
    "crossmember_height_m": (0.060, 0.150),
    "crossmember_thickness_m": (0.002, 0.008),
}
MAX_WALL_RATIO = 0.10

# The dataset applies the same torque to each design, even when the track changes.
TORQUE_NM = 5_000.0
CASE_NAMES = ("static_bending", "fixed_torque_torsion")
CASE_TABLES = dict(
    zip(
        CASE_NAMES,
        ("bending.csv", "torsion.csv"),
        strict=True,
    )
)
OUTPUT_DIRECTORY = Path("data/generated/ev_ladder_frame_bending_torsion_v1")
SCHEMA_VERSION = 2
type Row = dict[str, object]


def sample_geometry(count: int, seed: int) -> list[dict[str, float]]:
    """Sample eight geometry dimensions with conditional wall-thickness bounds.

    Parameters
    ----------
    count : int
        Number of designs in the Latin hypercube.
    seed : int
        Seed for deterministic sampling.

    Returns
    -------
    list of dict
        Geometry values in meters. Thickness quantiles are scaled to the
        admissible interval for each sampled tube width and height.
    """
    # The Latin hypercube starts in the unit cube. Map each sampled coordinate
    # into its physical interval after applying any section constraints.
    unit_design = qmc.LatinHypercube(
        d=len(BOUNDS_M),
        rng=seed,
    ).random(n=count)

    dimensions: list[dict[str, float]] = []
    for coordinates in unit_design:
        row: dict[str, float] = {}

        # Map each unit coordinate into its physical interval
        for (name, (lower, upper)), quantile in zip(
            BOUNDS_M.items(),
            coordinates,
            strict=True,
        ):
            if name.endswith("_thickness_m"):
                # Cap the wall using the smaller outside section dimension.
                family = name.removesuffix("_thickness_m")

                upper = min(
                    upper,
                    MAX_WALL_RATIO
                    * min(row[f"{family}_width_m"], row[f"{family}_height_m"]),
                )  # Cap the wall thickness

            row[name] = lower + float(quantile) * (upper - lower)

        dimensions.append(row)

    return dimensions


def sample_materials(catalog: Path, count: int, seed: int) -> list[CatalogEntry]:
    """Select intact material records with balanced family representation.

    Parameters
    ----------
    catalog : Path
        Curated catalog CSV with source provenance per row.
    count : int
        Number of material assignments needed.
    seed : int
        Seed used independently of the geometry sampler.

    Returns
    -------
    list of CatalogEntry
        Shuffled family schedule with grades and records sampled uniformly
        within their family and grade, respectively.
    """
    # Group treatments by grade so grades with many catalog rows don't receive
    # a higher sampling probability
    groups: dict[str, dict[tuple[str, str], list[CatalogEntry]]] = {}

    with catalog.open(encoding="utf-8", newline="") as stream:
        for row in DictReader(stream):
            entry = CatalogEntry.model_validate_strings(row)
            grade = (entry.standard.casefold(), entry.name.casefold())
            groups.setdefault(entry.family, {}).setdefault(grade, []).append(entry)

    if not groups:
        raise ValueError("the curated material catalog is empty")

    # Cycle through the families for balance, then shuffle their row assignments.
    rng = Random(seed)
    families = list(islice(cycle(sorted(groups)), count))
    rng.shuffle(families)

    return [
        rng.choice(rng.choice(list(groups[family].values()))) for family in families
    ]  # Sample one row per family in the shuffled schedule


def solve_design(dimensions: dict[str, float], entry: CatalogEntry) -> list[CaseRow]:
    """Run the standardized bending and torsion fixtures for one design.

    Parameters
    ----------
    dimensions : dict of str to float
        Eight SI dimensions for the fixed ladder topology.
    entry : CatalogEntry
        Curated material assigned to every member.

    Returns
    -------
    list of dict
        Bending and torsion export rows sharing the same model ID.
    """
    # Keep the reference topology and substitute the sampled outside dimensions
    # and tube sections.
    geometry = replace(
        reference_ladder_geometry(
            wheelbase_m=dimensions["wheelbase_m"],
            overall_width_m=dimensions["overall_width_m"],
        ),
        rail_section=RectangularTube(
            width_m=dimensions["rail_width_m"],
            height_m=dimensions["rail_height_m"],
            thickness_m=dimensions["rail_thickness_m"],
        ),
        crossmember_section=RectangularTube(
            width_m=dimensions["crossmember_width_m"],
            height_m=dimensions["crossmember_height_m"],
            thickness_m=dimensions["crossmember_thickness_m"],
        ),
    )

    # Make the model with the sampled geometry and the selected material
    model = build_ladder(geometry=geometry, material=entry.to_material())

    # The force pair makes a roll moment equal to one force times the track
    # Separate simulations attach the appropriate restraints to the same model
    force_per_side_n = TORQUE_NM / geometry.centerline_spacing_m
    bending = solve_linear(bending_simulation(model=model))
    torsion = solve_linear(
        torsion_simulation(
            model=model,
            name=CASE_NAMES[1],
            force_per_side_n=force_per_side_n,
        )
    )

    # Both case rows carry the same design inputs for a later join on model ID.
    inputs: CaseRow = {
        **dimensions,
        **entry.model_dump(),
        "mass_kg": FrameMass(result=bending).calculate(),
    }

    return [
        *case_rows(bending, inputs=inputs, metrics=case_responses),
        *case_rows(
            torsion,
            inputs={**inputs, "applied_roll_torque_nm": TORQUE_NM},
            metrics=torsion_responses,
        ),
    ]


def run_sweep(
    *, count: int, seed: int, catalog: Path, output: Path, resume: bool = False
) -> None:
    """Run or resume a sweep and publish the saved tables and manifest.

    Parameters
    ----------
    count : int
        Number of sampled designs to attempt.
    seed : int
        Seed for the geometry and material schedules.
    catalog : Path
        Curated material CSV.
    output : Path
        Run directory for the checkpoint and final tables.
    resume : bool, optional
        Reuse an existing checkpoint only when its configuration matches.
    """
    if count < 1 or seed < 0:
        raise ValueError("count must be positive and seed must be nonnegative")
    started = perf_counter()

    # Check which catalog bytes the sweep will sample and record their provenance.
    catalog_bytes = catalog.read_bytes()
    catalog_manifest = catalog.with_suffix(".manifest.json")
    provenance = (
        loads(catalog_manifest.read_text()) if catalog_manifest.exists() else None
    )
    catalog_digest = sha256(catalog_bytes).hexdigest()
    if provenance is not None and provenance["catalog_sha256"] != catalog_digest:
        raise ValueError("catalog content differs from its provenance manifest")

    # Include the shared study inputs, toolkit, and lockfile in the run identity.
    # A checkpoint can only resume with the original source and configuration.
    root = Path(__file__).resolve().parents[2]
    fingerprint = sha256()
    for path in sorted(
        [
            *root.glob("src/chassis/**/*.py"),
            *Path(__file__).resolve().parent.glob("*.py"),
            root / "studies/__init__.py",
            root / "studies/_fixtures.py",
            root / "studies/_case_metrics.py",
            root / "studies/materials.py",
            root / "studies/reference_ladder.py",
            root / "uv.lock",
        ]
    ):
        fingerprint.update(
            path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes()
        )

    config: Row = {
        "schema_version": SCHEMA_VERSION,
        "samples": count,
        "seed": seed,
        "bounds_m": BOUNDS_M,
        "max_wall_ratio": MAX_WALL_RATIO,
        "torque_nm": TORQUE_NM,
        "topology": "five_crossmember_reference_ladder",
        "cases": CASE_NAMES,
        "case_tables": CASE_TABLES,
        "catalog_sha256": catalog_digest,
        "catalog_provenance": provenance,
        "source_and_lock_sha256": fingerprint.hexdigest(),
        "versions": {
            name: version(name) for name in ("PyNiteFEA", "scipy", "pandas", "pyarrow")
        },
    }

    # Serialize the configuration to a canonical JSON string for checkpoint comparison and hashing
    serialized = dumps(config, sort_keys=True, allow_nan=False)
    config_hash = sha256(serialized.encode()).hexdigest()
    dimensions = sample_geometry(count, seed)
    materials = sample_materials(catalog, count, seed)

    output.mkdir(parents=True, exist_ok=resume)
    checkpoint = output / "checkpoint.sqlite3"
    if resume and not checkpoint.is_file():
        raise FileNotFoundError(f"no checkpoint at {checkpoint}")

    # Each sampled design gets one checkpoint record containing both case rows
    # or an explanation of why the design failed.
    with closing(connect(checkpoint)) as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS configuration (value TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS attempts (
                sample_index INTEGER PRIMARY KEY, success INTEGER, payload TEXT
            );
        """)

        saved = connection.execute("SELECT value FROM configuration").fetchone()
        if saved is None:
            connection.execute("INSERT INTO configuration VALUES (?)", (serialized,))
            connection.commit()
        elif saved[0] != serialized:
            raise ValueError(
                "resume requires the same inputs, source and dependency versions"
            )

        finished = {
            row[0] for row in connection.execute("SELECT sample_index FROM attempts")
        }
        # Iterate through the designs in order, skipping any that were already completed
        for index, (design, entry) in enumerate(
            zip(
                dimensions,
                materials,
                strict=True,
            )
        ):
            if index in finished:
                continue

            start_design = perf_counter()
            inputs: CaseRow = {
                "sample_index": index,
                "config_hash": config_hash,
                "generation_seed": seed,
            }

            try:
                cases = solve_design(design, entry)
                runtime_s = perf_counter() - start_design
                payload = [{**row, **inputs, "runtime_s": runtime_s} for row in cases]
                encoded = dumps(payload, allow_nan=False)
                success = 1
            except (ValueError, SolverError) as error:
                encoded = dumps(
                    {
                        **design,
                        **entry.model_dump(),
                        **inputs,
                        "failure_type": type(error).__name__,
                        "reason": str(error),
                        "runtime_s": perf_counter() - start_design,
                    },
                    allow_nan=False,
                )
                success = 0

            # Commit each design before moving on so it survives an interruption.
            connection.execute(
                "INSERT OR IGNORE INTO attempts VALUES (?, ?, ?)",
                (index, success, encoded),
            )
            connection.commit()
            if (index + 1) % 100 == 0:
                print(f"Processed {index + 1}/{count}", flush=True)

        # Read back the full checkpoint in sample order, including resumed rows.
        rows: list[CaseRow] = []
        failures: list[CaseRow] = []
        for success, encoded in connection.execute(
            "SELECT success, payload FROM attempts ORDER BY sample_index"
        ):
            if success:
                rows.extend(loads(encoded))
            else:
                failures.append(loads(encoded))

    # Stage complete files first, then replace the published files one at a time.
    case_tables = {
        case: [row for row in rows if row["case_name"] == case] for case in CASE_NAMES
    }
    completed = len(case_tables[CASE_NAMES[0]])

    # Write the case tables, failures, and manifest to a temporary directory and atommically move them to the output directory
    with TemporaryDirectory(dir=output) as temp_dir:
        staging = Path(temp_dir)
        names = ["failures.csv", "manifest.json"]
        for case, filename in CASE_TABLES.items():
            write_case_table(case_tables[case], staging / filename)
        names = [*CASE_TABLES.values(), *names]
        failure_table = (
            DataFrame(failures)
            if failures
            else DataFrame(
                columns=[
                    "sample_index",
                    "material_id",
                    "failure_type",
                    "reason",
                ]
            )
        )

        failure_table.to_csv(staging / "failures.csv", index=False)
        (staging / "manifest.json").write_text(
            dumps(
                {
                    **config,
                    "config_hash": config_hash,
                    "completed": completed,
                    "failed": len(failures),
                    "invocation_wall_time_s": perf_counter() - started,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        for name in names:
            (staging / name).replace(output / name)

    print(f"Saved {completed}/{count} designs to {output} ({len(failures)} failures)")
    if not completed:
        raise ValueError(f"all designs failed; see {output / 'failures.csv'}")


def main() -> None:
    """Parse the sweep settings and run the dataset generator."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20_261_206)
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIRECTORY)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_sweep(
        count=args.samples,
        seed=args.seed,
        catalog=args.catalog,
        output=args.output,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
