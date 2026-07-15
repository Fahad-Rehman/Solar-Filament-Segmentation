#!/usr/bin/env python3
"""Command-line entry point for the Phase 2 grouped split."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from filament_pipeline.data.grouped_split import (  # noqa: E402
    SplitValidationError,
    build_grouped_split,
    load_split_config,
)


def build_parser() -> argparse.ArgumentParser:
    """Return the Phase 2 command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Create the single deterministic physical-observation and temporal-cluster "
            "development split. No conversion, model, inference, or training work is performed."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "phase2.toml",
        help="Path to the Phase 2 TOML configuration.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Structured console logging threshold.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run Phase 2 and return a CI-suitable status code."""

    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s %(message)s",
    )
    try:
        config = load_split_config(args.config)
        result = build_grouped_split(config)
    except SplitValidationError as exc:
        logging.getLogger("filament_pipeline.phase2.cli").error(
            "Phase 2 gate failed: %s", exc
        )
        return 1
    except (FileNotFoundError, ImportError, json.JSONDecodeError, OSError, RuntimeError) as exc:
        logging.getLogger("filament_pipeline.phase2.cli").error(
            "Phase 2 build could not complete (%s): %s", type(exc).__name__, exc
        )
        return 2
    except KeyboardInterrupt:
        logging.getLogger("filament_pipeline.phase2.cli").error("Phase 2 build interrupted")
        return 130

    counts = result.summary["counts"]["physical_observations_by_split"]
    print(f"Phase 2 split directory: {config.output_dir}")
    print(
        "Physical observations: "
        f"development_train={counts['development_train']}, "
        f"validation={counts['validation']}, "
        f"quarantine_test_temporal={counts['quarantine_test_temporal']}, "
        f"official_test={counts['official_test']}"
    )
    print(f"Generated files: {len(result.generated_files)}")
    print("Phase 2 grouped split gate passed; Phase 3 was not started")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
