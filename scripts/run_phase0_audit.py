#!/usr/bin/env python3
"""Command-line entry point for the read-only Phase 0 dataset audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from filament_pipeline.data.phase0_audit import load_config, run_audit  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser without running the audit."""

    parser = argparse.ArgumentParser(
        description=(
            "Audit raw MAGFiLO images and COCO annotations without creating "
            "splits, conversions, model artifacts, or training outputs."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "phase0.toml",
        help="Path to Phase 0 TOML configuration.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the audit and return a process status suitable for CI."""

    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        result = run_audit(config)
    except (FileNotFoundError, ImportError, ModuleNotFoundError, ValueError) as exc:
        print(f"Phase 0 audit could not start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Phase 0 audit interrupted", file=sys.stderr)
        return 130

    summary_path = config.evidence_dir / "summary.json"
    print(f"Phase 0 evidence: {summary_path}")
    print(f"Generated files: {len(result.generated_files)}")
    if not result.passed_integrity_gate:
        print(f"Dataset integrity gate blocked by {result.fatal_count} fatal issue(s)")
        return 1
    print("Dataset integrity gate passed; Phase 1 was not started")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
