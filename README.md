# EV Chassis ML

This project investigates how accurately machine learning models can predict
the structural response of an EV ladder-frame chassis. PyNite beam simulations
provide the training targets for static bending and torsion.

[Read the full technical report](docs/EV_Chassis_ML_Report.pdf)

Models use the right-handed FLU frame (+X forward, +Y left, +Z up).
See the [PyNite model notes](docs/pynite.md) for modeling conventions.
See the [reference ladder geometry](docs/reference-model.md) for the CAD
mapping, assumptions, and a Python example.
Run the [reference simulations](docs/reference-simulations.md) to inspect
bending, torsion, and the comparison with the published results.

## Setup

Install Python 3.12 and uv, then run from the repository root:

```bash
uv sync --locked
```

## Train and evaluate the ML models

Run this command from the repository root after the bending and torsion CSVs
are available:

```bash
uv run python -m studies.ml --output results/course_v1_local
```

Use `--strategy model` to keep identical geometries together while testing
new geometries. Use `--learning-curve` to compare error as the amount of
training data increases. Run with `--help` for all split and screening options.

The default split groups designs by material grade. Training saves split
assignments, fitted estimators, held-out predictions, metrics, screening
decisions, and a manifest. Use a fresh output directory for each rerun.

Use the project environment as the notebook kernel or start JupyterLab from
the repository root with `uv run --with jupyterlab jupyter lab`. The
[evaluation notebook](notebooks/model_evaluation.ipynb) displays the saved
grade-holdout comparison alongside the selected geometry run. Set
`EV_CHASSIS_ML_RUN=results/course_v1_local` before starting the notebook kernel
to analyze your material-grade rerun directly.

## Reproduce the course comparison

```bash
uv run python -m studies.ml --strategy model --learning-curve --output results/course_v1_geometry_local
uv run python -m studies.paper_comparison --table-7-variants
EV_CHASSIS_ML_RUN=results/course_v1_geometry_local uv run --with jupyterlab jupyter lab
```

Run the notebook cells to produce the analyses. The repository includes the
course result tables, and both model notebooks load fitted estimators from your
local training run. The evaluation notebook
prints the run path, split strategy, and available learning-curve file in its
first output.

Notebook plots are saved as PNGs in [`notebooks/figures`](notebooks/figures).
Plots from alternate training runs are saved in a subfolder named after the run.

- [Dataset EDA](notebooks/dataset_eda.ipynb) explores the sweep and published results.
- [Model evaluation](notebooks/model_evaluation.ipynb) compares the holdouts, checks analytical bending, and times the evaluators on matched designs.
- [Chassis optimization](notebooks/chassis_optimization.ipynb) runs both minimum-mass searches and verifies their finalists in PyNite.
- [Course results and assumptions](docs/course-results.md)

## Development checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run basedpyright --pythonpath .venv/bin/python
uv run pytest -q
```

Unit tests mirror the source layout beneath `tests/unit/`. For example,
`src/chassis/models/sections.py` maps to `tests/unit/chassis/models/test_sections.py`.
Analytical solver benchmarks live in `tests/verification/`.
