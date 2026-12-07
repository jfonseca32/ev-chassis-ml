"""Build and save flat tables with one row per solved load case."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
from hashlib import sha256
from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory

from pandas import DataFrame

from chassis.models.model import BeamModel
from chassis.models.sections import CircularTube, RectangularTube
from chassis.results.linear import CaseResult, LinearResult

type Scalar = str | int | float | bool | None
type CaseRow = dict[str, Scalar]

IDENTITY_COLUMNS = ("model_id", "simulation_id", "case_name", "solver_version")


def _fingerprint(definition: object) -> str:
    """Hash a JSON-compatible definition using a deterministic encoding.

    Used for model and simulation IDs that describe the ordered inputs, not a specific execution.

    Parameters
    ----------
    definition : object
        JSON-compatible values describing model or simulation inputs.

    Returns
    -------
    str
        SHA-256 digest of the encoded definition.
    """
    encoded = dumps(definition, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def _model_id(model: BeamModel) -> str:
    """Hash ordered beam inputs used to assemble the solver model.

    Parameters
    ----------
    model : BeamModel
        Model with its node coordinates, connectivity, sections and materials.

    Returns
    -------
    str
        Model ID shared by simulations that use the same model inputs.
    """
    members = []
    for member in model.members:
        section = member.section
        members.append(
            {
                "id": member.member_id,
                "ends": (member.start_node_id, member.end_node_id),
                "local_z": member.local_z_reference,
                "material": asdict(member.material),
                "section_type": type(section).__qualname__,
                "section": asdict(section)
                if isinstance(section, (CircularTube, RectangularTube))
                else asdict(section.properties),
            }
        )  # Iterate members in the same order as the model to avoid nondeterministic IDs
    return _fingerprint(
        {"nodes": [asdict(node) for node in model.nodes], "members": members}
    )

def case_rows(
    result: LinearResult,
    *,
    inputs: Mapping[str, Scalar] | None = None,
    metrics: Callable[[CaseResult], Mapping[str, Scalar]] | None = None,
) -> list[CaseRow]:
    """Collect one export row per solved case with caller-selected columns.

    Parameters
    ----------
    result : LinearResult
        Solved cases, original simulation and solver version.
    inputs : mapping of str to scalar, optional
        Flat columns shared across cases, such as dimensions and material ID.
    metrics : callable, optional
        Function computing the named metric columns for one solved case.
        A metric can return None for a missing or inapplicable value.

    Returns
    -------
    list of dict
        Case rows with model ID, simulation ID, case name, solver version,
        and the specified input and metric columns.

    Raises
    ------
    ValueError
        If custom columns replace an identity column or a metric column
        repeats an input column.

    Notes
    -----
    Identifiers describe the ordered inputs, not a specific execution.
    For custom beam sections, only their type name and solver section
    properties contribute to the model ID.
    """
    inputs = {} if inputs is None else inputs
    if set(IDENTITY_COLUMNS).intersection(inputs):
        raise ValueError("input columns must not use reserved identity names")

    # Add the model and simulation IDs to the shared input columns
    simulation = result.simulation
    model_id = _model_id(simulation.model)
    simulation_id = _fingerprint(
        {
            "model_id": model_id,
            "supports": [asdict(support) for support in simulation.supports],
            "cases": [asdict(case) for case in simulation.cases],
            "force_samples_per_member": simulation.force_samples_per_member,
        }
    )

    # Build one row per solved case with the requested columns
    rows: list[CaseRow] = []
    for name, case in result.cases.items():
        selected = metrics(case) if metrics is not None else {}
        
        if (
            set(IDENTITY_COLUMNS).intersection(selected)
            or inputs.keys() & selected.keys()
        ):
            raise ValueError("metric columns must not repeat identity or input columns")
        
        rows.append(
            {
                "model_id": model_id,
                "simulation_id": simulation_id,
                "case_name": name,
                "solver_version": result.solver_version,
                **inputs,
                **selected,
            }
        )

    return rows


def write_case_table(rows: Iterable[CaseRow], path: Path) -> None:
    """Write case rows to a CSV or Parquet table.

    Parameters
    ----------
    rows : iterable of dict
        Rows with the required identity columns and any selected values.
    path : Path
        Destination ending in .csv or .parquet.

    Raises
    ------
    ValueError
        If the destination has an unsupported extension or a nonempty
        table is missing an identity value.
    """
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".parquet"}:
        raise ValueError("case table path must end in .csv or .parquet")

    records = list(rows)  # iterable to check for missing identity values
    if any(
        not isinstance(row.get(column), str) or not row[column]
        for row in records
        for column in IDENTITY_COLUMNS
    ):
        raise ValueError("case rows must contain all identity values")

    # Build a DataFrame with the requested rows and columns
    table = DataFrame(records) if records else DataFrame(columns=list(IDENTITY_COLUMNS))

    # Write the table to a temporary file and atomically move it to the final path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staging = Path(temp_dir) / path.name
        if suffix == ".csv":
            table.to_csv(staging, index=False)
        else:
            table.to_parquet(staging, index=False)
        staging.replace(path)
