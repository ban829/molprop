"""Command-line interface.

    molprop fetch        # download raw bioactivity data from ChEMBL
    molprop prepare      # standardise structures and featurise
    molprop train        # compare models, fit the best, score the hold-out set
    molprop prioritise   # rank compounds with drug-likeness gates
    molprop all          # every stage in order

Every command takes ``--config`` so a run is fully described by its config file.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH, Config
from .pipeline import (
    run_all,
    stage_fetch,
    stage_prepare,
    stage_prioritise,
    stage_train,
)
from .provenance import RunManifest

LOGGER = logging.getLogger("molprop")


def configure_logging(verbosity: int = 0) -> None:
    level = logging.DEBUG if verbosity > 0 else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    # RDKit and matplotlib are noisy at DEBUG level.
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="molprop",
        description=(
            "Molecular property prediction and compound prioritisation: "
            "ChEMBL -> RDKit -> scikit-learn -> ranked shortlist."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML config file",
    )
    parser.add_argument("-v", "--verbose", action="count", default=0, help="Verbose logging")

    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    subparsers.add_parser("fetch", help="Download raw bioactivity data from ChEMBL")
    subparsers.add_parser("prepare", help="Standardise structures and compute features")
    subparsers.add_parser("train", help="Compare models and evaluate the best one")
    subparsers.add_parser("prioritise", help="Rank compounds for follow-up")

    all_parser = subparsers.add_parser("all", help="Run every stage in order")
    all_parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Reuse the raw data already on disk instead of re-downloading",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    try:
        config = Config.load(args.config)
    except (FileNotFoundError, ValueError) as error:
        LOGGER.error("Could not load config: %s", error)
        return 2

    LOGGER.info("Config: %s", config.source)

    try:
        if args.command == "all":
            run_all(config, skip_fetch=args.skip_fetch)
            return 0

        manifest = RunManifest(config=config.as_dict())
        if args.command == "fetch":
            stage_fetch(config, manifest)
        elif args.command == "prepare":
            stage_prepare(config, manifest)
        elif args.command == "train":
            summary = stage_train(config, manifest)
            LOGGER.info(
                "Selected %s | hold-out %s",
                summary["selected_model"],
                {k: round(v, 3) for k, v in summary["holdout_metrics"].items()},
            )
        elif args.command == "prioritise":
            stage_prioritise(config, manifest)

        manifest_path = Path(config.get("report.manifest_path", "results/run_manifest.json"))
        RunManifest.append_to(manifest_path, manifest)
        return 0

    except KeyboardInterrupt:
        LOGGER.warning("Interrupted.")
        return 130
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as error:
        LOGGER.error("%s: %s", type(error).__name__, error)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
