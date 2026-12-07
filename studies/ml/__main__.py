"""Run an EV ladder frame training experiment."""

from argparse import ArgumentParser
from pathlib import Path

from studies.ml.train import TrainingConfig, run_training

DATASET = Path("data/generated/ev_ladder_frame_bending_torsion_v1")
OUTPUT = Path("results/course_v1")


def main() -> None:
    """Read the dataset path and experiment options, then start training."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--strategy", choices=("grade", "model"), default="grade")
    parser.add_argument("--calibration-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--deflection-limit-mm", type=float, default=3.0)
    parser.add_argument("--stiffness-limit-nm-per-deg", type=float, default=5_000.0)
    parser.add_argument("--min-yield-factor", type=float, default=2.0)
    parser.add_argument("--learning-curve", action="store_true")
    run_training(TrainingConfig(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
