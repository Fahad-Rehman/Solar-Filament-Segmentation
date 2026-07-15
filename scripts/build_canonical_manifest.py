#!/usr/bin/env python3
"""Command-line entry point for the Phase 1 canonical manifest build."""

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

from filament_pipeline.data.canonical_manifest import (  # noqa: E402
    ManifestValidationError,
    build_canonical_manifest,
    load_manifest_config,
)


def build_parser() -> argparse.ArgumentParser:
    """Return the Phase 1 command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Build the deterministic canonical CSV/Parquet manifest while "
            "preserving every source annotation variant. This command does "
            "not create train/validation splits or convert annotations."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "phase1.toml",
        help="Path to Phase 1 TOML configuration.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Structured console logging threshold.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run Phase 1 and return a CI-suitable nonzero status on violations."""

    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s %(message)s",
    )
    try:
        config = load_manifest_config(args.config)
        result = build_canonical_manifest(config)
    except ManifestValidationError as exc:
        logging.getLogger("filament_pipeline.phase1.cli").error(
            "Phase 1 gate failed: %s", exc
        )
        return 1
    except (FileNotFoundError, ImportError, json.JSONDecodeError, OSError, RuntimeError) as exc:
        logging.getLogger("filament_pipeline.phase1.cli").error(
            "Phase 1 build could not complete (%s): %s", type(exc).__name__, exc
        )
        return 2
    except KeyboardInterrupt:
        logging.getLogger("filament_pipeline.phase1.cli").error(
            "Phase 1 build interrupted"
        )
        return 130

    counts = result.summary["counts"]
    print(f"Phase 1 canonical directory: {config.canonical_dir}")
    print(
        "Rows: "
        f"train={counts['train_manifest_records']}, "
        f"test={counts['test_manifest_records']}, "
        f"combined={counts['combined_manifest_records']}"
    )
    print(
        "Physical train groups: "
        f"{counts['unique_train_physical_observations']}"
    )
    print(f"Generated files: {len(result.generated_files)}")
    print("Phase 1 canonical manifest gate passed; Phase 2 was not started")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
