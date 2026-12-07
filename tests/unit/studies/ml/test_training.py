"""Check how training assigns designs to splits and saves its results."""

from json import dumps, loads
from pathlib import Path

import numpy as np
from pandas import DataFrame, read_csv

from studies.ml.dataset import FEATURES, TARGETS
from studies.ml.train import TrainingConfig, run_training


def test_training_exports_frozen_grade_split(tmp_path: Path) -> None:
    """Run the full training workflow using synthetic bending and torsion rows.

    Check that every material grade stays in one partition, each model reports
    all four responses, and the saved screening counts account for every design.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for the synthetic case tables and test artifacts.
    """
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    rows = []
    for family in ("steel", "aluminum"):
        for grade in range(6):
            for specimen in range(3):
                index = len(rows)
                width = 0.07 + index * 0.0005
                features = (
                    2.0 + index * 0.01,
                    1.3,
                    width,
                    0.14,
                    0.004,
                    0.055,
                    0.08,
                    0.003,
                    200e9 if family == "steel" else 73e9,
                    77e9 if family == "steel" else 27e9,
                    0.30,
                )
                rows.append(
                    {
                        **dict(zip(FEATURES, features, strict=True)),
                        "model_id": f"model-{index}",
                        "family": family,
                        "standard": "test",
                        "name": f"{family}-{grade}",
                        "material_id": f"{family}-{grade}-{specimen}",
                        "config_hash": "synthetic",
                        "yield_strength_pa": 250e6,
                    }
                )
    inputs = DataFrame(rows)
    index = np.arange(len(inputs), dtype=float)
    inputs.assign(
        simulation_id="bending-" + inputs["model_id"],
        case_name="static_bending",
        peak_vertical_displacement_m=0.001 + index * 0.0001,
        peak_nominal_stress_pa=10e6 + index * 2e6,
    ).to_csv(dataset / "bending.csv", index=False)
    inputs.assign(
        simulation_id="torsion-" + inputs["model_id"],
        case_name="fixed_torque_torsion",
        torsional_stiffness_nm_per_rad=500_000 + index * 4_000,
        peak_nominal_stress_pa=25e6 + index * 1e6,
    ).to_csv(dataset / "torsion.csv", index=False)
    (dataset / "manifest.json").write_text(
        dumps(
            {
                "schema_version": 2,
                "topology": "five_crossmember_reference_ladder",
                "torque_nm": 5000,
                "config_hash": "synthetic",
                "completed": len(inputs),
                "case_tables": {
                    "static_bending": "bending.csv",
                    "fixed_torque_torsion": "torsion.csv",
                },
            }
        )
    )

    output = tmp_path / "run"
    run_training(
        TrainingConfig(dataset=dataset, output=output, folds=2, learning_curve=True)
    )
    assignments = read_csv(output / "splits.csv")
    metrics = read_csv(output / "metrics.csv")
    screening = read_csv(output / "screening.csv")
    manifest = loads((output / "manifest.json").read_text())

    assert len(assignments) == len(inputs)
    assert np.all(np.asarray(assignments.groupby("group_id")["split"].nunique()) == 1)
    assert set(assignments["split"]) == {"development", "calibration", "test"}
    assert set(metrics["model"]) == {"median", "ridge", "extra_trees", "physics_ridge"}
    assert set(metrics["target"]) == set(TARGETS)
    assert set(metrics["split"]) == {"calibration", "test"}
    assert (
        screening["accepted"] + screening["rejected"] + screening["deferred"]
    ).equals(screening["n"])
    assert len(manifest["split_sha256"]) == 64
    assert (output / "predictions.parquet").is_file()
    assert (output / "models.pkl").is_file()
    assert (output / "learning_curve.csv").is_file()
