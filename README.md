# EV Chassis ML

This project investigates how accurately machine learning models can predict
the structural response of an EV ladder-frame chassis. PyNite beam simulations
provide the training targets for static bending and torsion.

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

## Development checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run basedpyright --pythonpath .venv/bin/python
uv run pytest -q
```

Unit tests mirror the source layout beneath `tests/unit/`. For example,
`src/chassis/sections.py` maps to `tests/unit/chassis/test_sections.py`.
Analytical solver benchmarks live in `tests/verification/`.
