"""Run the course EV ladder-frame bending and torsion sweep."""

from argparse import ArgumentParser
from pathlib import Path

from studies.ev_ladder_frame_bending_torsion.sweep import run_sweep
from studies.materials import CATALOG_PATH

OUTPUT_DIRECTORY = Path("data/generated/ev_ladder_frame_bending_torsion_v1")


def main() -> None:
    """Parse the run settings and start or resume the sweep."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10_000)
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
