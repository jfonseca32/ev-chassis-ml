"""Define the regressors and prepare inputs from chassis geometry and material.

Each regression family fits one estimator per response. The physics-informed
Ridge model also uses tube section properties and response-specific scaling.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from chassis.models.sections import RectangularTube
from studies.ml.dataset import DIMENSIONS, FEATURES, TARGETS

type ModelName = Literal["median", "ridge", "extra_trees", "physics_ridge"]
type Estimator = DummyRegressor | ExtraTreesRegressor | Pipeline
type Matrix = NDArray[np.float64]
type Parameters = dict[str, int | float]

# Alpha controls the Ridge penalty, leaf size controls Extra Trees, and
# polynomial degree controls which feature interactions Ridge can represent.
HYPERPARAMETER_GRID: dict[ModelName, tuple[Parameters, ...]] = {
    "median": ({},),
    "ridge": tuple({"alpha": alpha} for alpha in (0.03, 0.3, 2.0)),
    "extra_trees": tuple({"min_samples_leaf": leaf} for leaf in (1, 4, 12)),
    "physics_ridge": tuple(
        {"degree": degree, "alpha": alpha}
        for degree in (2, 3)
        for alpha in (0.03, 0.3, 2.0)
    ),
}


@dataclass(frozen=True)
class ModelInputs:
    """Keep both feature representations and target scales aligned by design.

    The physics-informed Ridge model uses the extra section features and the
    target scales. The median baseline, raw Ridge, and Extra Trees receive
    the raw feature matrix.

    Attributes
    ----------
    raw : ndarray
        Raw model features in logarithmic coordinates, plus Poisson's ratio.
    physics : ndarray
        Raw features plus the logarithms of each tube section's two second
        moments of area and Saint-Venant torsion constant.
    physics_scales : ndarray
        One positive scale per design and target. See `model_inputs` for
        the assumptions behind each scale and how predictions are converted
        back to reporting units.
    """

    raw: Matrix
    physics: Matrix
    physics_scales: Matrix


def model_inputs(frame: DataFrame) -> ModelInputs:
    """Compute regression features and target scales entirely from model inputs.

    Parameters
    ----------
    frame : DataFrame
        One row per model with the ordered raw feature columns.

    Returns
    -------
    ModelInputs
        Raw and physics features, plus a scale per model and target.

    Notes
    -----
    The physics-informed Ridge model divides each target by its scale
    before taking the logarithm. After prediction, it exponentiates the
    fitted value and multiplies by the same scale to recover the target
    in its reporting units. The four columns follow the target order:

    - Bending deflection uses 1 GPa / E because elastic deflection scales
      approximately with 1 / E for fixed geometry and load.
    - Bending stress uses L h / I_y, where L is wheelbase, h is rail height,
      and I_y is the rail's second moment of area about its local y axis.
      A simple rail model gives a bending moment proportional to L under
      a fixed load, and the extreme-fiber distance is h / 2.
    - Torsional stiffness uses G / 1 GPa to factor out a leading elastic
      contribution. Frame geometry and rail bending also affect stiffness.
    - Nominal stress in the torsion case uses L h / (s I_y), where s is the
      rail centerline spacing (outside frame width minus rail width). The
      fixed roll torque T generates an opposing force T / s on each rail.
      A cantilever rail estimate gives a moment of (T / s) L and an
      extreme-fiber stress of (T / 2) L h / (s I_y).

    The 1 GPa reference is 1e9 Pa and makes the modulus ratios
    dimensionless. Fixed load factors and unit conversions contribute
    constant offsets in log space. The learned intercept can absorb
    those offsets, while the regression learns the remaining frame
    effects from the solved targets.
    """
    dimensions = frame[list(DIMENSIONS)].to_numpy(dtype=float)  # Raw geometry in meters
    raw = np.column_stack(
        (
            np.log(frame[list(FEATURES[:-1])].to_numpy(dtype=float)),
            frame["poissons_ratio"],
        )
    )  # Raw features in logarithmic coordinates, plus Poisson's ratio

    # Evaluate the rail and crossmember sections once each per design.
    properties: list[Matrix] = []
    for offset in (2, 5):
        values = []
        for width, height, thickness in dimensions[:, offset : offset + 3]:
            section = RectangularTube(
                width_m=width,
                height_m=height,
                thickness_m=thickness,
            ).properties
            values.append((section.iy_m4, section.iz_m4, section.j_m4))
        properties.append(np.asarray(values, dtype=float))

    # Store the scales in the same column order as the four response targets.
    wheelbase, frame_width, rail_width, rail_height = dimensions[:, :4].T
    bending_stress_scale = (
        wheelbase * rail_height / properties[0][:, 0]
    )  # wheelbase * rail_height / Iy
    physics_scales = np.column_stack(
        (
            1e9 / frame["youngs_modulus_pa"],
            bending_stress_scale,
            frame["shear_modulus_pa"] / 1e9,
            bending_stress_scale / (frame_width - rail_width),
        )
    )
    return ModelInputs(
        raw=raw,
        physics=np.column_stack((raw, np.log(np.column_stack(properties)))),
        physics_scales=physics_scales,
    )


def fit_target(
    name: ModelName,
    inputs: ModelInputs,
    *,
    target_index: int,
    rows: NDArray[np.intp],
    actual: Matrix,
    parameters: Parameters,
    seed: int,
    jobs: int,
) -> Estimator:
    """Fit one response estimator using only the specified development rows.

    Parameters
    ----------
    name : ModelName
        Model family to instantiate.
    inputs : ModelInputs
        Pre-solve features and per-target scales for the complete joined table.
    target_index : int
        Column position in the shared target order.
    rows : ndarray
        Integer row positions to include in fitting.
    actual : ndarray
        Target values in reporting units, in the shared target order.
    parameters : dict
        One setting of the model family's hyperparameters.
    seed, jobs : int
        Random seed and Extra Trees worker count.

    Returns
    -------
    Estimator
        Fitted estimator. For log-space models, use `predict_target` to
        return predictions to their reporting units.
    """
    x = inputs.physics if name == "physics_ridge" else inputs.raw
    y = actual[rows, target_index]
    if name == "physics_ridge":
        # Fit the remaining response after taking out the approximate physical scale.
        y = y / inputs.physics_scales[rows, target_index]
    if name != "median":
        # Log-space fitting makes relative errors comparable across target magnitudes.
        y = np.log(y)

    estimator: Estimator
    match name:
        case "median":
            # Use the median of the training targets as a baseline prediction
            estimator = DummyRegressor(strategy="median")
        case "ridge":
            estimator = make_pipeline(
                StandardScaler(), Ridge(alpha=float(parameters["alpha"]))
            )
        case "extra_trees":
            estimator = ExtraTreesRegressor(
                n_estimators=128,
                min_samples_leaf=int(parameters["min_samples_leaf"]),
                random_state=seed,
                n_jobs=jobs,
            )
        case "physics_ridge":
            estimator = make_pipeline(
                StandardScaler(),
                PolynomialFeatures(
                    degree=int(parameters["degree"]), include_bias=False
                ),  # Add polynomial features to capture nonlinear relationships
                Ridge(
                    alpha=float(parameters["alpha"])
                ),  # Strength of the coefficient penalty
            )
    estimator.fit(x[rows], y)
    return estimator


def predict_target(
    name: ModelName,
    estimator: Estimator,
    inputs: ModelInputs,
    *,
    target_index: int,
    rows: NDArray[np.intp],
) -> Matrix:
    """Undo the target transforms applied during fitting and return physical values.

    Parameters
    ----------
    name : ModelName
        Model family used to fit the estimator.
    estimator : Estimator
        Fitted target estimator.
    inputs : ModelInputs
        Pre-solve features and scales for the requested data.
    target_index : int
        Column position in the shared target order.
    rows : ndarray
        Integer row positions to predict.

    Returns
    -------
    ndarray
        One value per requested row, in the target's reporting units.
    """
    x = inputs.physics if name == "physics_ridge" else inputs.raw
    predicted = np.asarray(estimator.predict(x[rows]), dtype=float)
    if name != "median":
        predicted = np.exp(
            predicted
        )  # Exponentiate to recover the original target scale after log transformation
    if name == "physics_ridge":
        predicted *= inputs.physics_scales[rows, target_index]
    return predicted


@dataclass(frozen=True)
class ResponseModel:
    """Predict the four chassis responses with one set of fitted estimators.

    Attributes
    ----------
    name : ModelName
        Regression family shared by all four estimators.
    estimators : tuple of Estimator
        Fitted estimators in the shared target order.
    """

    name: ModelName
    estimators: tuple[Estimator, ...]

    def predict(self, frame: DataFrame) -> DataFrame:
        """Predict all four responses for a table of new models.

        Parameters
        ----------
        frame : DataFrame
            Model inputs with the columns required by the feature builder.

        Returns
        -------
        DataFrame
            Predictions in reporting units with the original model index.
        """
        inputs = model_inputs(frame)
        rows = np.arange(len(frame))
        return DataFrame(
            {
                target: predict_target(
                    self.name,
                    estimator,
                    inputs,
                    target_index=index,
                    rows=rows,
                )
                for index, (target, estimator) in enumerate(
                    zip(TARGETS, self.estimators, strict=True)
                )
            },
            index=frame.index,
        )
