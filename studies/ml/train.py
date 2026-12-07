"""Train regression models on PyNite responses and compare their predictions.

Development rows are used to choose settings and fit each model. Calibration
rows are used to estimate how much room to allow for prediction error near a
screening limit. Test rows give a separate estimate of final model performance.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import file_digest
from importlib.metadata import version
from json import dumps
from pathlib import Path
from pickle import dump
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame, concat
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from studies.ml.dataset import (
    DIMENSIONS,
    FEATURES,
    TARGETS,
    assign_splits,
    load_dataset,
)
from studies.ml.models import (
    HYPERPARAMETER_GRID,
    Estimator,
    ModelName,
    Parameters,
    ResponseModel,
    fit_target,
    model_inputs,
    predict_target,
)

TARGET_UNITS = ("mm", "MPa", "N·m/deg", "MPa")


@dataclass(frozen=True, kw_only=True)
class TrainingConfig:
    """Set the options for one training and evaluation run.

    Parameters
    ----------
    dataset, output : Path
        Directory containing the bending and torsion exports, and a new
        directory for the fitted models and evaluation files.
    seed : int, optional
        Seed for split allocation, validation folds, and models.
    strategy : {"grade", "model"}, optional
        Grouping used to allocate the holdout sets and validation folds.
    calibration_fraction, test_fraction : float, optional
        Fractions of groups reserved to estimate screening error and evaluate
        the finished models, respectively.
    folds, jobs : int, optional
        Number of cross-validation folds within development and number of
        workers used to fit Extra Trees.
    deflection_limit_mm, stiffness_limit_nm_per_deg, min_yield_factor : float, optional
        Maximum deflection, minimum torsional stiffness, and minimum yield
        safety factor used to count screening decisions after training.
    learning_curve : bool, optional
        Refit with increasing amounts of development data and score each fit
        on the same validation fold.
    """

    dataset: Path
    output: Path
    seed: int = 20261207
    strategy: Literal["grade", "model"] = "grade"
    calibration_fraction: float = 0.15
    test_fraction: float = 0.15
    folds: int = 3
    jobs: int = 1
    deflection_limit_mm: float = 3.0
    stiffness_limit_nm_per_deg: float = 5_000.0
    min_yield_factor: float = 2.0
    learning_curve: bool = False

    def __post_init__(self) -> None:
        """Require enough folds for cross-validation and positive screening limits.

        Raises
        ------
        ValueError
            If there are fewer than two folds, less than one worker, or a
            screening limit is nonpositive or nonfinite.
        """
        if self.folds < 2 or self.jobs < 1:
            raise ValueError("use at least two validation folds and one worker")

        limits = (
            self.deflection_limit_mm,
            self.stiffness_limit_nm_per_deg,
            self.min_yield_factor,
        )

        if not all(np.isfinite(value) and value > 0 for value in limits):
            raise ValueError("screening limits must be finite and positive")


def _utilization(
    values: NDArray[np.float64],
    yield_strength_mpa: NDArray[np.float64],
    config: TrainingConfig,
) -> NDArray[np.float64]:
    """Express each design's closest approach to a screening limit as a ratio.

    Parameters
    ----------
    values : ndarray
        Solved or predicted responses in the shared target order and reporting
        units.
    yield_strength_mpa : ndarray
        Known material yield strength per design.
    config : TrainingConfig
        Screening limits for the current run.

    Returns
    -------
    ndarray
        The largest ratio per design. A value at or below one satisfies all
        four limits. A value above one means at least one limit is exceeded.

    Notes
    -----
    Deflection is divided by its maximum allowed value. The stiffness ratio
    uses minimum required stiffness divided by the measured or predicted
    stiffness, so greater stiffness also produces a smaller ratio. Each
    stress ratio divides nominal stress by allowable stress, which is yield
    strength divided by the required safety factor.
    """
    return np.maximum.reduce(
        [
            values[:, 0] / config.deflection_limit_mm,
            config.min_yield_factor * values[:, 1] / yield_strength_mpa,
            config.stiffness_limit_nm_per_deg / values[:, 2],
            config.min_yield_factor * values[:, 3] / yield_strength_mpa,
        ]
    )


def response_scores(predictions: DataFrame) -> DataFrame:
    """Compare predicted and solved responses separately for each model and target.

    Parameters
    ----------
    predictions : DataFrame
        One row per model, design, and response. Rows include both the
        calibration and test partitions and retain the material family.

    Returns
    -------
    DataFrame
        Counts, MAE, RMSE, R squared, and 95th-percentile absolute errors
        for each partition, both pooled and separated by material family.
        Absolute errors are expressed in the target's reporting units.
    """
    rows = []
    keys = ["model", "split", "target", "unit", "family"]
    table = concat([predictions.assign(family="all"), predictions], ignore_index=True)
    for key, group in table.groupby(keys, sort=False):
        assert isinstance(key, tuple)
        actual = group["actual"].to_numpy(dtype=float)
        predicted = group["predicted"].to_numpy(dtype=float)

        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n": len(group),
                "mae": mean_absolute_error(actual, predicted),
                "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
                "r2": r2_score(actual, predicted)
                if len(group) >= 2 and np.ptp(actual)
                else None,
                "p95_absolute_error": float(
                    np.quantile(np.abs(actual - predicted), 0.95)
                ),
            }
        )

    return DataFrame(rows)


def screening_results(
    frame: DataFrame,
    assignments: DataFrame,
    actual: NDArray[np.float64],
    predictions: Mapping[str, NDArray[np.float64]],
    config: TrainingConfig,
) -> DataFrame:
    """Count incorrect pass and fail predictions and flag uncertain designs.

    Use the calibration designs to estimate a margin for prediction error.
    When that margin puts a design on both sides of a screening limit, flag
    the design for a direct PyNite check.

    Parameters
    ----------
    frame, assignments : DataFrame
        Design rows with yield strength in pascals, and the corresponding
        development, calibration, or test assignment for each row.
    actual : ndarray
        PyNite responses used to determine whether each design passes the
        screening limits.
    predictions : mapping of str to ndarray
        Predicted responses in the same order as the PyNite responses.
    config : TrainingConfig
        Illustrative limits for the screening scenario.

    Returns
    -------
    DataFrame
        Incorrect passes and fails before applying the margin, accepted and
        rejected counts after applying it, and the number of designs flagged
        for a direct solve. Results include all calibration and test designs
        and a separate subset whose solved utilization lies within 5% of one.

    Notes
    -----
    Utilization is the largest ratio of demand to allowable response across
    the four limits. A value of one is the pass/fail boundary. The margin is
    the 95th percentile of the absolute difference between predicted and
    solved log utilization on the calibration designs. The log difference
    measures error as a ratio, so the same margin represents a relative error
    for both lightly and heavily loaded designs.

    Accept a design when the upper end of the prediction interval is at or
    below the limit. Reject it when the lower end is above the limit.
    Otherwise, defer the decision to PyNite. The table records the observed
    share of errors within the margin for each partition. This share can
    change when the model sees a different distribution of designs.
    """
    yield_strength = frame["yield_strength_pa"].to_numpy(dtype=float) / 1e6
    actual_util = _utilization(actual, yield_strength, config)
    calibration = assignments["split"].eq("calibration").to_numpy()
    rows = []
    for model, prediction in predictions.items():
        predicted_util = _utilization(prediction, yield_strength, config)
        log_error = np.abs(np.log(predicted_util) - np.log(actual_util))
        buffer = float(np.quantile(log_error[calibration], 0.95, method="higher"))
        prediction_log = np.log(predicted_util)
        confident_pass = prediction_log + buffer <= 0
        confident_fail = prediction_log - buffer > 0
        for split_name in ("calibration", "test"):
            in_split = assignments["split"].eq(split_name).to_numpy()
            for slice_name, mask in (
                ("all", in_split),
                ("near_limit", in_split & (np.abs(actual_util - 1.0) <= 0.05)),
            ):
                actual_pass = actual_util[mask] <= 1
                predicted_pass = predicted_util[mask] <= 1
                accepts = confident_pass[mask]
                rejects = confident_fail[mask]
                rows.append(
                    {
                        "model": model,
                        "split": split_name,
                        "slice": slice_name,
                        "n": int(mask.sum()),
                        "false_passes": int(np.sum(predicted_pass & ~actual_pass)),
                        "false_fails": int(np.sum(~predicted_pass & actual_pass)),
                        "accepted": int(accepts.sum()),
                        "rejected": int(rejects.sum()),
                        "deferred": int((~accepts & ~rejects).sum()),
                        "buffered_false_passes": int(np.sum(accepts & ~actual_pass)),
                        "buffered_false_fails": int(np.sum(rejects & actual_pass)),
                        "empirical_coverage": (
                            float(np.mean(log_error[mask] <= buffer))
                            if mask.any()
                            else None
                        ),
                        "utilization_log_buffer": buffer,
                    }
                )
    return DataFrame(rows)


def run_training(config: TrainingConfig) -> None:
    """Train the response models and save the results needed to repeat the run.

    Compare hyperparameter settings by cross-validation within development,
    then fit the selected setting on all development rows. Use calibration
    predictions to set the screening margin and keep test predictions for
    evaluation. Save the fitted models, split assignments, predictions,
    scores, and provenance for analysis in the notebook.

    Parameters
    ----------
    config : TrainingConfig
        Dataset path, split settings, screening limits, and output location.

    Raises
    ------
    FileExistsError
        If the output directory already exists.
    ValueError
        If there are too few development groups for the requested folds.
    """
    if config.output.exists():
        raise FileExistsError(f"use a fresh training output directory: {config.output}")
    start = perf_counter()
    frame, fingerprints = load_dataset(config.dataset)
    assignments = assign_splits(
        frame,
        strategy=config.strategy,
        seed=config.seed,
        calibration_fraction=config.calibration_fraction,
        test_fraction=config.test_fraction,
    )
    development = np.flatnonzero(assignments["split"].eq("development").to_numpy())
    held_out = np.flatnonzero(assignments["split"].ne("development").to_numpy())
    groups = assignments["group_id"].to_numpy()[development]
    if len(set(groups)) < config.folds:
        raise ValueError(
            "too few development groups for the requested validation folds"
        )

    # Keep entire grade or geometry groups together within each development fold.
    # Map the fold indices back to the matching rows in the full case table.
    splitter = GroupKFold(n_splits=config.folds, shuffle=True, random_state=config.seed)
    folds = [
        (development[fit], development[check])
        for fit, check in splitter.split(development, groups=groups)
    ]
    inputs = model_inputs(frame)
    actual = frame[list(TARGETS)].to_numpy(dtype=float)
    held_out_frames: list[DataFrame] = []
    screening_predictions: dict[str, NDArray[np.float64]] = {}
    models: dict[ModelName, ResponseModel] = {}
    selected: dict[str, dict[str, Parameters]] = {}
    cross_validation: list[dict[str, object]] = []
    timings: list[dict[str, object]] = []

    for name, parameter_options in HYPERPARAMETER_GRID.items():
        model_started = perf_counter()
        print(f"Fitting {name}", flush=True)
        estimators: list[Estimator] = []
        selected[name] = {}
        estimates = np.full_like(actual, np.nan)
        metadata = assignments.iloc[held_out][["split"]].copy()
        metadata["family"] = frame.iloc[held_out]["family"]

        for index, target in enumerate(TARGETS):
            # Choose settings using development folds and score each target in
            # its reporting units so the MAE has a physical interpretation.
            candidates = []
            for parameters in parameter_options:
                errors = []
                for fit, check in folds:
                    estimator = fit_target(
                        name,
                        inputs,
                        target_index=index,
                        rows=fit,
                        actual=actual,
                        parameters=parameters,
                        seed=config.seed,
                        jobs=config.jobs,
                    )
                    predicted = predict_target(
                        name, estimator, inputs, target_index=index, rows=check
                    )
                    errors.append(mean_absolute_error(actual[check, index], predicted))
                score = float(np.mean(errors))
                candidates.append((score, parameters))
                cross_validation.append(
                    {
                        "model": name,
                        "target": target,
                        "parameters": dumps(parameters, sort_keys=True),
                        "mean_mae": score,
                        "sd_mae": float(np.std(errors)),
                    }
                )

            # Refit the winning setting on all development rows before making
            # predictions for calibration and test.
            parameters = min(candidates, key=lambda candidate: candidate[0])[1]
            selected[name][target] = parameters
            estimator = fit_target(
                name,
                inputs,
                target_index=index,
                rows=development,
                actual=actual,
                parameters=parameters,
                seed=config.seed,
                jobs=config.jobs,
            )
            estimators.append(estimator)
            predicted = predict_target(
                name, estimator, inputs, target_index=index, rows=held_out
            )
            estimates[held_out, index] = predicted
            held_out_frames.append(
                metadata.assign(
                    model=name,
                    target=target,
                    unit=TARGET_UNITS[index],
                    actual=actual[held_out, index],
                    predicted=predicted,
                ).reset_index()
            )

        models[name] = ResponseModel(name=name, estimators=tuple(estimators))
        screening_predictions[name] = estimates
        timings.append({"model": name, "fit_cv_eval_s": perf_counter() - model_started})

    # Combine the calibration and test predictions for each model and target into a single table
    predictions = concat(held_out_frames, ignore_index=True)
    metrics = response_scores(predictions)
    screening = screening_results(
        frame, assignments, actual, screening_predictions, config
    )
    curve = []
    if config.learning_curve:
        # The first development fold stays fixed. Subsets use complete groups
        # and grow in a nested, seeded order.
        fit, check = folds[0]
        group_ids = assignments["group_id"].to_numpy()[fit]
        order = np.random.default_rng(config.seed).permutation(sorted(set(group_ids)))
        ordered_fit = np.concatenate([fit[group_ids == group] for group in order])
        group_sizes = np.asarray(
            [np.count_nonzero(group_ids == group) for group in order]
        )
        endpoints = np.cumsum(group_sizes)
        sizes = sorted(
            {
                int(endpoints[np.searchsorted(endpoints, n)])
                for n in (250, 500, 1000, 2000)
                if n < len(fit)
            }
            | {len(fit)}
        )
        for name in ("ridge", "extra_trees", "physics_ridge"):
            for index, target in enumerate(TARGETS):
                for size in sizes:
                    estimator = fit_target(
                        name,
                        inputs,
                        target_index=index,
                        rows=ordered_fit[:size],
                        actual=actual,
                        parameters=selected[name][target],
                        seed=config.seed,
                        jobs=config.jobs,
                    )
                    predicted = predict_target(
                        name, estimator, inputs, target_index=index, rows=check
                    )
                    curve.append(
                        {
                            "model": name,
                            "target": target,
                            "unit": TARGET_UNITS[index],
                            "n_train": size,
                            "n_validation": len(check),
                            "mae": mean_absolute_error(actual[check, index], predicted),
                        }
                    )

    # Save the split assignments, predictions, scores, and fitted models
    config.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=config.output.parent) as temp_dir:
        output = Path(temp_dir) / "run"
        output.mkdir()
        split_path = output / "splits.csv"
        assignments.to_csv(split_path)
        with split_path.open("rb") as stream:
            split_hash = file_digest(stream, "sha256").hexdigest()
        predictions.to_parquet(output / "predictions.parquet", index=False)
        metrics.to_csv(output / "metrics.csv", index=False)
        screening.to_csv(output / "screening.csv", index=False)
        DataFrame(cross_validation).to_csv(output / "cross_validation.csv", index=False)
        DataFrame(timings).to_csv(output / "timings.csv", index=False)
        if curve:
            DataFrame(curve).to_csv(output / "learning_curve.csv", index=False)
        with (output / "models.pkl").open("wb") as stream:
            dump(models, stream)

        settings = {
            **asdict(config),
            "dataset": str(config.dataset),
            "output": str(config.output),
        }
        manifest = {
            "settings": settings,
            "input_sha256": fingerprints,
            "split_sha256": split_hash,
            "split_counts": assignments["split"].value_counts().to_dict(),
            "split_group_counts": assignments.groupby("split")["group_id"]
            .nunique()
            .to_dict(),
            "raw_features": FEATURES,
            "geometry_features": DIMENSIONS,
            "targets_and_units": dict(zip(TARGETS, TARGET_UNITS, strict=True)),
            "selected_parameters": selected,
            "versions": {
                name: version(name) for name in ("numpy", "pandas", "scikit-learn")
            },
            "elapsed_s": perf_counter() - start,
        }
        (output / "manifest.json").write_text(
            dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        output.rename(config.output)

    print(f"Saved training results to {config.output}")
