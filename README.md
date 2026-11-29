# EV Chassis ML

This project investigates how accurately machine learning models can predict
the structural response of an EV ladder-frame chassis. PyNite beam simulations
provide the training targets for static bending and torsion.

## Setup

Install Python 3.12 and uv, then run from the repository root:

```bash
uv sync --locked
```

## Development checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run basedpyright src
```
