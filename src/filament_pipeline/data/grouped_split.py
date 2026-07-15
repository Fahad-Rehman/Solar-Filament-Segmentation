"""Create the deterministic, leakage-safe Phase 2 development split.

The split is derived from the immutable Phase 1 canonical manifest. Physical
observations are summarized without choosing an annotation variant, while the
60-second temporal cluster is the indivisible development assignment unit.
Official-test image content is never used for candidate scoring.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import statistics
import tempfile
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import canonical_manifest as canonical


LOGGER = logging.getLogger("filament_pipeline.phase2")

DEVELOPMENT_TRAIN = "development_train"
VALIDATION = "validation"
QUARANTINE = "quarantine_test_temporal"
OFFICIAL_TEST = "official_test"
LABELED_SPLITS = (DEVELOPMENT_TRAIN, VALIDATION, QUARANTINE)
ALL_SPLITS = LABELED_SPLITS + (OFFICIAL_TEST,)

RECORD_MANIFEST_COLUMNS: tuple[str, ...] = canonical.MANIFEST_COLUMNS


@dataclass(frozen=True)
class GroupFieldSpec:
    """One ordered group-assignment field."""

    name: str
    logical_type: str
    nullable: bool
    description: str


GROUP_FIELD_SPECS: tuple[GroupFieldSpec, ...] = (
    GroupFieldSpec("physical_image_id", "string", False, "Stable Phase 1 physical-image ID."),
    GroupFieldSpec("group_id", "string", False, "Stable physical-observation grouping key."),
    GroupFieldSpec("dataset_partition", "string", False, "Source partition: train or test."),
    GroupFieldSpec("temporal_cluster_60s_id", "string", False, "Phase 1 60-second temporal component."),
    GroupFieldSpec("split", "string", False, "Frozen Phase 2 assignment."),
    GroupFieldSpec("is_temporally_connected_to_test", "bool", False, "Phase 1 cross-test temporal flag."),
    GroupFieldSpec("annotation_variant_count", "int32", True, "Independent train variants; null for test."),
    GroupFieldSpec("source_record_count", "int32", False, "Canonical rows for this physical observation."),
    GroupFieldSpec("capture_timestamp", "timestamp_us", False, "Naive source capture timestamp."),
    GroupFieldSpec("capture_year", "int32", False, "Calendar year used for labeled-data balance."),
    GroupFieldSpec("site_suffix", "string", True, "Source filename suffix without semantic renaming."),
    GroupFieldSpec("image_sha256", "string", False, "Physical JPEG SHA-256."),
    GroupFieldSpec("median_instance_count", "float64", True, "Median across train variants; null for test."),
    GroupFieldSpec("median_foreground_fraction", "float64", True, "Median stored-area fraction across variants; null for test."),
    GroupFieldSpec("median_polygon_vertex_count", "float64", True, "Median polygon vertex count across variants; null for test."),
    GroupFieldSpec("category_1_proportion", "float64", True, "Aggregate train category-1 proportion; null for test."),
    GroupFieldSpec("category_2_proportion", "float64", True, "Aggregate train category-2 proportion; null for test."),
    GroupFieldSpec("category_3_proportion", "float64", True, "Aggregate train category-3 proportion; null for test."),
    GroupFieldSpec("category_4_proportion", "float64", True, "Aggregate train category-4 proportion; null for test."),
    GroupFieldSpec("deterministic_assignment_seed", "int64", False, "Frozen base seed."),
    GroupFieldSpec("split_policy_version", "string", False, "Frozen Phase 2 policy identifier."),
)

GROUP_ASSIGNMENT_COLUMNS: tuple[str, ...] = tuple(
    field.name for field in GROUP_FIELD_SPECS
)

_OUTPUT_NAMES: Mapping[str, str] = {
    "group_assignments_csv": "group_assignments.csv",
    "group_assignments_parquet": "group_assignments.parquet",
    "development_train_csv": "development_train_manifest.csv",
    "development_train_parquet": "development_train_manifest.parquet",
    "validation_csv": "validation_manifest.csv",
    "validation_parquet": "validation_manifest.parquet",
    "quarantine_csv": "quarantine_test_temporal_manifest.csv",
    "quarantine_parquet": "quarantine_test_temporal_manifest.parquet",
    "official_test_csv": "official_test_manifest.csv",
    "official_test_parquet": "official_test_manifest.parquet",
    "summary_json": "split_summary.json",
    "schema_json": "split_schema.json",
    "checksums_json": "split_checksums.json",
}

_MANIFEST_OUTPUT_KEYS: Mapping[str, tuple[str, str]] = {
    DEVELOPMENT_TRAIN: ("development_train_csv", "development_train_parquet"),
    VALIDATION: ("validation_csv", "validation_parquet"),
    QUARANTINE: ("quarantine_csv", "quarantine_parquet"),
    OFFICIAL_TEST: ("official_test_csv", "official_test_parquet"),
}


class SplitValidationError(ValueError):
    """A fatal Phase 2 input, leakage, determinism, or boundary violation."""


@dataclass(frozen=True)
class SplitConfig:
    """Resolved Phase 2 configuration."""

    config_path: Path
    project_root: Path
    raw_root: Path
    canonical_dir: Path
    canonical_manifest_parquet: Path
    canonical_schema_json: Path
    canonical_summary_json: Path
    canonical_checksums_json: Path
    output_dir: Path
    output_names: Mapping[str, str]
    seed: int
    schema_version: int
    policy_version: str
    hash_algorithm: str
    expected_manifest_checksums_sha256: str
    expected_validation_assignment_sha256: str
    expected_canonical_records: int
    expected_labeled_records: int
    expected_labeled_groups: int
    expected_test_records: int
    expected_quarantine_groups: int
    expected_eligible_groups: int
    expected_source_annotations: int
    target_validation_fraction: float
    min_validation_fraction: float
    max_validation_fraction: float
    candidate_count: int
    verify_reproducible_build: bool
    parquet_compression: str

    @property
    def output_paths(self) -> dict[str, Path]:
        """Return all required Phase 2 output paths."""

        return {key: self.output_dir / name for key, name in self.output_names.items()}


@dataclass(frozen=True)
class SplitBuildResult:
    """Successful Phase 2 build result."""

    summary: Mapping[str, Any]
    generated_files: tuple[Path, ...]
    output_sha256: Mapping[str, str]
    raw_unchanged: bool
    canonical_unchanged: bool

    @property
    def passed_phase2_gate(self) -> bool:
        """Whether the Phase 2 gate passed without modifying its inputs."""

        return (
            self.raw_unchanged
            and self.canonical_unchanged
            and bool(self.summary.get("phase_gate", {}).get("grouped_split_passed"))
            and not bool(self.summary.get("phase_gate", {}).get("phase3_started"))
        )


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SplitValidationError(f"{label} must be a table/object")
    return value


def _resolve(base: Path, value: str | Path) -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def load_split_config(path: str | Path) -> SplitConfig:
    """Load and strictly validate the Phase 2 TOML configuration."""

    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        payload = tomllib.load(handle)
    project = _mapping(payload.get("project"), "[project]")
    inputs = _mapping(payload.get("inputs"), "[inputs]")
    policy = _mapping(payload.get("split"), "[split]")
    outputs = _mapping(payload.get("outputs"), "[outputs]")

    project_root = _resolve(config_path.parent, str(project.get("project_root", "..")))
    output_names = {
        key: str(outputs.get(key, default)) for key, default in _OUTPUT_NAMES.items()
    }
    config = SplitConfig(
        config_path=config_path,
        project_root=project_root,
        raw_root=_resolve(project_root, str(project["raw_root"])),
        canonical_dir=_resolve(project_root, str(inputs["canonical_dir"])),
        canonical_manifest_parquet=_resolve(
            project_root, str(inputs["canonical_manifest_parquet"])
        ),
        canonical_schema_json=_resolve(project_root, str(inputs["canonical_schema_json"])),
        canonical_summary_json=_resolve(project_root, str(inputs["canonical_summary_json"])),
        canonical_checksums_json=_resolve(
            project_root, str(inputs["canonical_checksums_json"])
        ),
        output_dir=_resolve(project_root, str(outputs["output_dir"])),
        output_names=output_names,
        seed=int(project.get("seed", 2026)),
        schema_version=int(policy.get("schema_version", 1)),
        policy_version=str(policy["policy_version"]),
        hash_algorithm=str(policy.get("hash_algorithm", "sha256")).lower(),
        expected_manifest_checksums_sha256=str(
            policy["expected_manifest_checksums_sha256"]
        ),
        expected_validation_assignment_sha256=str(
            policy["expected_validation_assignment_sha256"]
        ),
        expected_canonical_records=int(policy["expected_canonical_records"]),
        expected_labeled_records=int(policy["expected_labeled_records"]),
        expected_labeled_groups=int(policy["expected_labeled_groups"]),
        expected_test_records=int(policy["expected_test_records"]),
        expected_quarantine_groups=int(policy["expected_quarantine_groups"]),
        expected_eligible_groups=int(policy["expected_eligible_groups"]),
        expected_source_annotations=int(policy["expected_source_annotations"]),
        target_validation_fraction=float(policy["target_validation_fraction"]),
        min_validation_fraction=float(policy["min_validation_fraction"]),
        max_validation_fraction=float(policy["max_validation_fraction"]),
        candidate_count=int(policy["candidate_count"]),
        verify_reproducible_build=bool(policy.get("verify_reproducible_build", True)),
        parquet_compression=str(policy.get("parquet_compression", "zstd")),
    )
    _validate_config(config)
    return config


def _validate_config(config: SplitConfig) -> None:
    required = (
        config.raw_root,
        config.canonical_dir,
        config.canonical_manifest_parquet,
        config.canonical_schema_json,
        config.canonical_summary_json,
        config.canonical_checksums_json,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing Phase 2 input(s): " + ", ".join(missing))
    if config.seed != 2026:
        raise SplitValidationError("Phase 2 requires seed=2026")
    if config.policy_version != "phase2-grouped-temporal-v1":
        raise SplitValidationError("Unexpected Phase 2 split policy version")
    if config.hash_algorithm != "sha256":
        raise SplitValidationError("Phase 2 requires SHA-256")
    if len(config.expected_manifest_checksums_sha256) != 64 or any(
        character not in "0123456789abcdef"
        for character in config.expected_manifest_checksums_sha256
    ):
        raise SplitValidationError("Expected Phase 1 checksum-document hash is invalid")
    if len(config.expected_validation_assignment_sha256) != 64 or any(
        character not in "0123456789abcdef"
        for character in config.expected_validation_assignment_sha256
    ):
        raise SplitValidationError("Expected frozen validation-assignment hash is invalid")
    if (
        config.expected_validation_assignment_sha256
        != "5dc2a4481ce3c58c7bfb5114842ed9146588189638ac4ac1c6e4abe75bfdc2d8"
    ):
        raise SplitValidationError("Phase 2 validation assignment digest is frozen")
    if config.expected_quarantine_groups != 3 or config.expected_eligible_groups != 704:
        raise SplitValidationError("Phase 2 quarantine/eligible group policy is frozen")
    if config.expected_labeled_records != 1154 or config.expected_labeled_groups != 707:
        raise SplitValidationError("Phase 2 labeled source counts are frozen")
    if config.expected_canonical_records != 1334 or config.expected_test_records != 180:
        raise SplitValidationError("Phase 2 canonical/test counts are frozen")
    if config.expected_source_annotations != 8199:
        raise SplitValidationError("Phase 2 source annotation count is frozen")
    if not math.isclose(config.target_validation_fraction, 0.15):
        raise SplitValidationError("Phase 2 target validation fraction must be 0.15")
    if not math.isclose(config.min_validation_fraction, 0.14):
        raise SplitValidationError("Phase 2 minimum validation fraction must be 0.14")
    if not math.isclose(config.max_validation_fraction, 0.16):
        raise SplitValidationError("Phase 2 maximum validation fraction must be 0.16")
    if config.candidate_count != 4096:
        raise SplitValidationError("Phase 2 freezes candidate_count=4096")
    if not config.verify_reproducible_build:
        raise SplitValidationError("Phase 2 requires reproducibility verification")
    if config.parquet_compression not in {"zstd", "snappy", "gzip", "brotli", "none"}:
        raise SplitValidationError("Unsupported deterministic Parquet compression")
    if dict(config.output_names) != dict(_OUTPUT_NAMES):
        raise SplitValidationError("Phase 2 requires exactly the authorized output filenames")
    if len(set(config.output_names.values())) != len(config.output_names):
        raise SplitValidationError("Phase 2 output filenames must be unique")
    for name in config.output_names.values():
        if Path(name).name != name or name in {"", ".", ".."}:
            raise SplitValidationError("Phase 2 outputs must be plain filenames")
    if _is_relative_to(config.output_dir, config.raw_root):
        raise SplitValidationError("Split outputs must not be written under the raw root")
    if config.output_dir != (config.project_root / "splits").resolve():
        raise SplitValidationError("Phase 2 outputs must be published under splits/")
    if config.canonical_dir != (
        config.project_root / "data_processed" / "canonical"
    ).resolve():
        raise SplitValidationError("Phase 2 must consume the committed canonical directory")
    expected_canonical_paths = {
        "canonical_manifest_parquet": config.canonical_dir / "canonical_manifest.parquet",
        "canonical_schema_json": config.canonical_dir / "manifest_schema.json",
        "canonical_summary_json": config.canonical_dir / "manifest_summary.json",
        "canonical_checksums_json": config.canonical_dir / "manifest_checksums.json",
    }
    for field, expected_path in expected_canonical_paths.items():
        if getattr(config, field) != expected_path.resolve():
            raise SplitValidationError(
                f"Phase 2 input {field} must be the committed canonical artifact"
            )
    if _is_relative_to(config.output_dir, config.canonical_dir):
        raise SplitValidationError("Split outputs must not overwrite Phase 1 evidence")
    if config.output_dir == config.project_root:
        raise SplitValidationError("Phase 2 requires the dedicated splits directory")
    for path in config.output_paths.values():
        if path.parent != config.output_dir or _is_relative_to(path, config.raw_root):
            raise SplitValidationError(f"Invalid Phase 2 output path: {path}")


def _group_schema() -> Any:
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise RuntimeError("Pinned pyarrow is mandatory for Phase 2") from exc
    types = {
        "string": pa.string(),
        "int32": pa.int32(),
        "int64": pa.int64(),
        "float64": pa.float64(),
        "bool": pa.bool_(),
        "timestamp_us": pa.timestamp("us"),
    }
    return pa.schema(
        [pa.field(spec.name, types[spec.logical_type], nullable=spec.nullable) for spec in GROUP_FIELD_SPECS]
    )


def _ordered_group_row(values: Mapping[str, Any]) -> dict[str, Any]:
    if set(values) != set(GROUP_ASSIGNMENT_COLUMNS):
        missing = sorted(set(GROUP_ASSIGNMENT_COLUMNS) - set(values))
        extras = sorted(set(values) - set(GROUP_ASSIGNMENT_COLUMNS))
        raise SplitValidationError(f"Group schema mismatch; missing={missing}, extras={extras}")
    return {column: values[column] for column in GROUP_ASSIGNMENT_COLUMNS}


def _median(values: Sequence[int | float]) -> float:
    return float(statistics.median(values))


def build_physical_group_summaries(
    canonical_rows: Sequence[Mapping[str, Any]], config: SplitConfig
) -> tuple[dict[str, Any], ...]:
    """Aggregate canonical rows to one supported summary per physical group."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in canonical_rows:
        grouped[str(row["group_id"])].append(row)
    summaries: list[dict[str, Any]] = []
    constant_fields = (
        "physical_image_id",
        "dataset_partition",
        "temporal_cluster_60s_id",
        "is_temporally_connected_to_test",
        "capture_timestamp",
        "source_site_suffix",
        "image_sha256",
    )
    for group_id, rows in sorted(grouped.items()):
        first = rows[0]
        for field in constant_fields:
            if any(row[field] != first[field] for row in rows):
                raise SplitValidationError(f"Canonical group {group_id} has inconsistent {field}")
        partition = str(first["dataset_partition"])
        if partition not in {"train", "test"}:
            raise SplitValidationError(f"Unsupported canonical partition: {partition}")
        capture = first["capture_timestamp"]
        if not isinstance(capture, datetime):
            raise SplitValidationError(f"Invalid capture timestamp in group {group_id}")

        if partition == "train":
            variant_counts = {int(row["annotation_variant_count"]) for row in rows}
            if variant_counts != {len(rows)}:
                raise SplitValidationError(f"Canonical variant count changed for {group_id}")
            instance_total = sum(int(row["instance_count"]) for row in rows)
            proportions = [
                sum(int(row[f"category_{category_id}_count"]) for row in rows)
                / instance_total
                for category_id in range(1, 5)
            ]
            annotation_variant_count: int | None = len(rows)
            median_instance: float | None = _median(
                [int(row["instance_count"]) for row in rows]
            )
            median_foreground: float | None = _median(
                [float(row["foreground_fraction_from_annotations"]) for row in rows]
            )
            median_vertices: float | None = _median(
                [int(row["total_polygon_vertex_count"]) for row in rows]
            )
        else:
            if len(rows) != 1:
                raise SplitValidationError("Official-test physical groups must have one metadata row")
            annotation_variant_count = None
            median_instance = None
            median_foreground = None
            median_vertices = None
            proportions = [None, None, None, None]

        summaries.append(
            _ordered_group_row(
                {
                    "physical_image_id": str(first["physical_image_id"]),
                    "group_id": group_id,
                    "dataset_partition": partition,
                    "temporal_cluster_60s_id": str(first["temporal_cluster_60s_id"]),
                    "split": "unassigned" if partition == "train" else OFFICIAL_TEST,
                    "is_temporally_connected_to_test": bool(
                        first["is_temporally_connected_to_test"]
                    ),
                    "annotation_variant_count": annotation_variant_count,
                    "source_record_count": len(rows),
                    "capture_timestamp": capture,
                    "capture_year": capture.year,
                    "site_suffix": first["source_site_suffix"],
                    "image_sha256": str(first["image_sha256"]),
                    "median_instance_count": median_instance,
                    "median_foreground_fraction": median_foreground,
                    "median_polygon_vertex_count": median_vertices,
                    "category_1_proportion": proportions[0],
                    "category_2_proportion": proportions[1],
                    "category_3_proportion": proportions[2],
                    "category_4_proportion": proportions[3],
                    "deterministic_assignment_seed": config.seed,
                    "split_policy_version": config.policy_version,
                }
            )
        )
    return tuple(summaries)


def _categorical_tv(
    reference: Sequence[Mapping[str, Any]],
    sample: Sequence[Mapping[str, Any]],
    field: str,
) -> float:
    reference_counts = Counter(row[field] for row in reference)
    sample_counts = Counter(row[field] for row in sample)
    keys = set(reference_counts) | set(sample_counts)
    return 0.5 * math.fsum(
        abs(reference_counts[key] / len(reference) - sample_counts[key] / len(sample))
        for key in keys
    )


def _quantile_edges(rows: Sequence[Mapping[str, Any]], field: str) -> tuple[float, ...]:
    values = sorted(float(row[field]) for row in rows)
    return tuple(values[round((len(values) - 1) * quantile)] for quantile in (0.2, 0.4, 0.6, 0.8))


def _binned_tv(
    reference: Sequence[Mapping[str, Any]],
    sample: Sequence[Mapping[str, Any]],
    field: str,
    edges: Sequence[float],
) -> float:
    def bin_index(row: Mapping[str, Any]) -> int:
        value = float(row[field])
        return sum(value > edge for edge in edges)

    reference_counts = Counter(bin_index(row) for row in reference)
    sample_counts = Counter(bin_index(row) for row in sample)
    keys = set(reference_counts) | set(sample_counts)
    return 0.5 * math.fsum(
        abs(reference_counts[key] / len(reference) - sample_counts[key] / len(sample))
        for key in keys
    )


def _balance_components(
    eligible: Sequence[Mapping[str, Any]], validation: Sequence[Mapping[str, Any]]
) -> dict[str, float]:
    """Return deterministic labeled-training-only distribution drift components."""

    components = {
        "site_suffix_total_variation": _categorical_tv(
            eligible, validation, "site_suffix"
        ),
        "capture_year_total_variation": _categorical_tv(
            eligible, validation, "capture_year"
        ),
        "annotation_variant_count_total_variation": _categorical_tv(
            eligible, validation, "annotation_variant_count"
        ),
    }
    for field, label in (
        ("median_instance_count", "median_instance_count_quintile_total_variation"),
        (
            "median_foreground_fraction",
            "median_foreground_fraction_quintile_total_variation",
        ),
        (
            "median_polygon_vertex_count",
            "median_polygon_vertex_count_quintile_total_variation",
        ),
    ):
        components[label] = _binned_tv(
            eligible, validation, field, _quantile_edges(eligible, field)
        )
    for category_id in range(1, 5):
        field = f"category_{category_id}_proportion"
        components[f"category_{category_id}_mean_proportion_absolute_drift"] = abs(
            statistics.fmean(float(row[field]) for row in eligible)
            - statistics.fmean(float(row[field]) for row in validation)
        )
    return components


def _candidate_cluster_order(
    cluster_ids: Sequence[str], seed: int, candidate_index: int
) -> list[str]:
    return sorted(
        cluster_ids,
        key=lambda cluster_id: (
            hashlib.sha256(
                f"{seed}:{candidate_index}:{cluster_id}".encode("utf-8")
            ).digest(),
            cluster_id,
        ),
    )


def select_grouped_assignments(
    group_summaries: Sequence[Mapping[str, Any]], config: SplitConfig
) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
    """Select one frozen split from deterministic temporal-cluster candidates."""

    train = [row for row in group_summaries if row["dataset_partition"] == "train"]
    test = [row for row in group_summaries if row["dataset_partition"] == "test"]
    quarantine = [row for row in train if row["is_temporally_connected_to_test"]]
    eligible = [row for row in train if not row["is_temporally_connected_to_test"]]
    if len(train) != config.expected_labeled_groups:
        raise SplitValidationError("Labeled physical-group count is not 707")
    if len(test) != config.expected_test_records:
        raise SplitValidationError("Official-test physical-group count is not 180")
    if len(quarantine) != config.expected_quarantine_groups:
        raise SplitValidationError("Quarantined labeled physical-group count is not exactly 3")
    if len(eligible) != config.expected_eligible_groups:
        raise SplitValidationError("Eligible labeled physical-group count is not 704")

    clusters: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in eligible:
        clusters[str(row["temporal_cluster_60s_id"])].append(row)
    cluster_ids = sorted(clusters)
    target_groups = round(len(eligible) * config.target_validation_fraction)
    best: tuple[tuple[Any, ...], set[str], dict[str, float], int, int, str] | None = None
    for candidate_index in range(config.candidate_count):
        chosen: set[str] = set()
        group_count = 0
        for cluster_id in _candidate_cluster_order(
            cluster_ids, config.seed, candidate_index
        ):
            size = len(clusters[cluster_id])
            if group_count + size <= target_groups:
                chosen.add(cluster_id)
                group_count += size
        validation_rows = [
            row for cluster_id in sorted(chosen) for row in clusters[cluster_id]
        ]
        components = _balance_components(eligible, validation_rows)
        balance_score = math.fsum(components.values())
        assignment_digest = hashlib.sha256(
            "".join(f"{cluster_id}\n" for cluster_id in sorted(chosen)).encode(
                "utf-8"
            )
        ).hexdigest()
        key = (
            abs(group_count - target_groups),
            balance_score,
            assignment_digest,
            candidate_index,
        )
        if best is None or key < best[0]:
            best = (
                key,
                chosen,
                components,
                candidate_index,
                group_count,
                assignment_digest,
            )
    if best is None:
        raise SplitValidationError("No deterministic split candidate was generated")

    _, validation_clusters, components, candidate_index, validation_count, digest = best
    if digest != config.expected_validation_assignment_sha256:
        raise SplitValidationError(
            "Selected validation assignment differs from the frozen Phase 2 split"
        )
    assigned: list[dict[str, Any]] = []
    for source in group_summaries:
        row = dict(source)
        if row["dataset_partition"] == "test":
            row["split"] = OFFICIAL_TEST
        elif row["is_temporally_connected_to_test"]:
            row["split"] = QUARANTINE
        elif row["temporal_cluster_60s_id"] in validation_clusters:
            row["split"] = VALIDATION
        else:
            row["split"] = DEVELOPMENT_TRAIN
        assigned.append(_ordered_group_row(row))
    split_rank = {
        DEVELOPMENT_TRAIN: 0,
        VALIDATION: 1,
        QUARANTINE: 2,
        OFFICIAL_TEST: 3,
    }
    assigned.sort(
        key=lambda row: (
            split_rank[str(row["split"])],
            str(row["group_id"]),
            str(row["physical_image_id"]),
        )
    )
    metadata = {
        "method": "stable SHA-256 ranked temporal-cluster candidates",
        "candidate_count": config.candidate_count,
        "selected_candidate_index": candidate_index,
        "base_seed": config.seed,
        "eligible_physical_observations": len(eligible),
        "eligible_temporal_assignment_units": len(clusters),
        "target_validation_physical_observations": target_groups,
        "selected_validation_physical_observations": validation_count,
        "selected_validation_temporal_assignment_units": len(validation_clusters),
        "validation_size_absolute_error": abs(validation_count - target_groups),
        "distribution_balance_score": math.fsum(components.values()),
        "distribution_balance_components": dict(sorted(components.items())),
        "validation_cluster_assignment_sha256": digest,
        "tie_breaking": "size error, balance score, assignment SHA-256, candidate index",
        "official_test_used_for_scoring": False,
    }
    return tuple(assigned), metadata


def derive_record_manifests(
    canonical_rows: Sequence[Mapping[str, Any]],
    group_assignments: Sequence[Mapping[str, Any]],
    config: SplitConfig,
) -> dict[str, list[dict[str, Any]]]:
    """Filter canonical records in canonical order and replace only ``split``."""

    del config
    assignment = {str(row["group_id"]): str(row["split"]) for row in group_assignments}
    if len(assignment) != len(group_assignments):
        raise SplitValidationError("Duplicate group_id in assignments")
    manifests = {name: [] for name in ALL_SPLITS}
    for source in canonical_rows:
        group_id = str(source["group_id"])
        if group_id not in assignment:
            raise SplitValidationError(f"Canonical group lacks assignment: {group_id}")
        split_name = assignment[group_id]
        if split_name not in manifests:
            raise SplitValidationError(f"Unsupported split assignment: {split_name}")
        values = {column: source[column] for column in RECORD_MANIFEST_COLUMNS}
        values["split"] = split_name
        manifests[split_name].append(values)
    return manifests


def _numeric_distribution(values: Sequence[float]) -> dict[str, int | float | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "median": float(statistics.median(values)),
        "mean": statistics.fmean(values),
        "max": max(values),
    }


def _distribution_for_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "physical_observations": len(rows),
        "site_suffix_counts": dict(sorted(Counter(str(row["site_suffix"]) for row in rows).items())),
        "capture_year_counts": {
            str(key): value
            for key, value in sorted(Counter(int(row["capture_year"]) for row in rows).items())
        },
        "annotation_variant_count_counts": {
            str(key): value
            for key, value in sorted(
                Counter(int(row["annotation_variant_count"]) for row in rows).items()
            )
        },
        "median_instance_count": _numeric_distribution(
            [float(row["median_instance_count"]) for row in rows]
        ),
        "median_foreground_fraction": _numeric_distribution(
            [float(row["median_foreground_fraction"]) for row in rows]
        ),
        "median_polygon_vertex_count": _numeric_distribution(
            [float(row["median_polygon_vertex_count"]) for row in rows]
        ),
        "mean_category_proportions": {
            str(category_id): statistics.fmean(
                float(row[f"category_{category_id}_proportion"]) for row in rows
            )
            for category_id in range(1, 5)
        },
    }


def _categorical_max_drift(
    reference: Sequence[Mapping[str, Any]], sample: Sequence[Mapping[str, Any]], field: str
) -> float:
    reference_counts = Counter(row[field] for row in reference)
    sample_counts = Counter(row[field] for row in sample)
    return max(
        abs(reference_counts[key] / len(reference) - sample_counts[key] / len(sample))
        for key in set(reference_counts) | set(sample_counts)
    )


def distribution_balance_summary(
    group_assignments: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize labeled-training distributions; official test is excluded."""

    labeled = [row for row in group_assignments if row["dataset_partition"] == "train"]
    development = [row for row in labeled if row["split"] == DEVELOPMENT_TRAIN]
    validation = [row for row in labeled if row["split"] == VALIDATION]
    quarantine = [row for row in labeled if row["split"] == QUARANTINE]
    eligible = development + validation
    components = _balance_components(eligible, validation)
    return {
        "source_scope": "labeled training physical observations only; official test excluded",
        "aggregation_policy": (
            "continuous/count fields use the median across independent variants; "
            "category proportions aggregate all variant counts without choosing a variant"
        ),
        "eligible_reference": _distribution_for_rows(eligible),
        "development_train": _distribution_for_rows(development),
        "validation": _distribution_for_rows(validation),
        "quarantine_test_temporal": _distribution_for_rows(quarantine),
        "validation_drift": {
            "balance_components": dict(sorted(components.items())),
            "balance_score": math.fsum(components.values()),
            "maximum_site_suffix_share_drift": _categorical_max_drift(
                eligible, validation, "site_suffix"
            ),
            "maximum_capture_year_share_drift": _categorical_max_drift(
                eligible, validation, "capture_year"
            ),
            "maximum_variant_count_share_drift": _categorical_max_drift(
                eligible, validation, "annotation_variant_count"
            ),
        },
    }


def _flatten_annotation_ids(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    values: list[str] = []
    for row in rows:
        encoded = row["source_annotation_ids"]
        if encoded is None:
            continue
        decoded = json.loads(str(encoded))
        if not isinstance(decoded, list):
            raise SplitValidationError("source_annotation_ids must encode an array")
        values.extend(str(value) for value in decoded)
    return values


def validate_split_outputs(
    config: SplitConfig,
    canonical_rows: Sequence[Mapping[str, Any]],
    group_assignments: Sequence[Mapping[str, Any]],
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    """Fail closed on count, identity, partition, or leakage violations."""

    if len(canonical_rows) != config.expected_canonical_records:
        raise SplitValidationError("Canonical manifest row count is not 1,334")
    canonical_train = [row for row in canonical_rows if row["dataset_partition"] == "train"]
    canonical_test = [row for row in canonical_rows if row["dataset_partition"] == "test"]
    if len(canonical_train) != config.expected_labeled_records:
        raise SplitValidationError("Labeled source-record count is not 1,154")
    if len(canonical_test) != config.expected_test_records:
        raise SplitValidationError("Official test record count is not 180")
    if len({row["group_id"] for row in canonical_train}) != config.expected_labeled_groups:
        raise SplitValidationError("Labeled physical-group count is not 707")
    if len(group_assignments) != config.expected_labeled_groups + config.expected_test_records:
        raise SplitValidationError("Group assignments must contain 887 physical observations")
    if any(tuple(row) != GROUP_ASSIGNMENT_COLUMNS for row in group_assignments):
        raise SplitValidationError("Group assignment schema/order changed")
    assignment_by_group = {str(row["group_id"]): row for row in group_assignments}
    if len(assignment_by_group) != len(group_assignments):
        raise SplitValidationError("A group_id is duplicated in group assignments")
    canonical_group_ids = {str(row["group_id"]) for row in canonical_rows}
    if set(assignment_by_group) != canonical_group_ids:
        raise SplitValidationError("Group assignments differ from canonical physical groups")

    train_assignments = [row for row in group_assignments if row["dataset_partition"] == "train"]
    test_assignments = [row for row in group_assignments if row["dataset_partition"] == "test"]
    quarantine = [row for row in train_assignments if row["split"] == QUARANTINE]
    development = [row for row in train_assignments if row["split"] == DEVELOPMENT_TRAIN]
    validation = [row for row in train_assignments if row["split"] == VALIDATION]
    if len(train_assignments) != config.expected_labeled_groups or len(test_assignments) != config.expected_test_records:
        raise SplitValidationError("Group-assignment partition counts changed")
    if any(row["split"] != OFFICIAL_TEST for row in test_assignments):
        raise SplitValidationError("An official test group entered a development split")
    if any(row["split"] not in LABELED_SPLITS for row in train_assignments):
        raise SplitValidationError("A labeled group has an unsupported assignment")
    if len(quarantine) != config.expected_quarantine_groups:
        raise SplitValidationError("quarantine physical-group count is not exactly 3")
    expected_quarantine = {
        str(row["group_id"])
        for row in canonical_train
        if bool(row["is_temporally_connected_to_test"])
    }
    actual_quarantine = {str(row["group_id"]) for row in quarantine}
    if len(expected_quarantine) != config.expected_quarantine_groups or actual_quarantine != expected_quarantine:
        raise SplitValidationError("Test-connected labeled groups escaped quarantine")
    if any(row["is_temporally_connected_to_test"] for row in development + validation):
        raise SplitValidationError("A test-connected group entered development or validation")
    if len(development) + len(validation) != config.expected_eligible_groups:
        raise SplitValidationError("Eligible labeled physical-group count is not 704")
    validation_fraction = len(validation) / config.expected_eligible_groups
    if not config.min_validation_fraction <= validation_fraction <= config.max_validation_fraction:
        raise SplitValidationError("Validation physical-group fraction is outside 14% to 16%")

    development_clusters = {str(row["temporal_cluster_60s_id"]) for row in development}
    validation_clusters = {str(row["temporal_cluster_60s_id"]) for row in validation}
    if development_clusters & validation_clusters:
        raise SplitValidationError("A temporal cluster crosses development_train and validation")

    recomputed_groups = build_physical_group_summaries(canonical_rows, config)
    expected_group_metadata = {
        str(row["group_id"]): row for row in recomputed_groups
    }
    for group_id, assignment in assignment_by_group.items():
        expected = expected_group_metadata[group_id]
        for field in GROUP_ASSIGNMENT_COLUMNS:
            if field != "split" and assignment[field] != expected[field]:
                raise SplitValidationError(
                    f"Group assignment differs from canonical field {field}: {group_id}"
                )
    split_rank = {
        DEVELOPMENT_TRAIN: 0,
        VALIDATION: 1,
        QUARANTINE: 2,
        OFFICIAL_TEST: 3,
    }
    assignment_keys = [
        (
            split_rank[str(row["split"])],
            str(row["group_id"]),
            str(row["physical_image_id"]),
        )
        for row in group_assignments
    ]
    if assignment_keys != sorted(assignment_keys):
        raise SplitValidationError("Group assignment row ordering is not deterministic")

    if set(manifests) != set(ALL_SPLITS):
        raise SplitValidationError("Record manifest set is incomplete")
    all_derived = [row for name in ALL_SPLITS for row in manifests[name]]
    if any(tuple(row) != RECORD_MANIFEST_COLUMNS for row in all_derived):
        raise SplitValidationError("Record manifest schema/order differs from canonical")
    canonical_by_id = {str(row["record_id"]): row for row in canonical_rows}
    derived_ids = [str(row["record_id"]) for row in all_derived]
    if len(derived_ids) != len(set(derived_ids)) or Counter(derived_ids) != Counter(
        canonical_by_id.keys()
    ):
        raise SplitValidationError(
            "labeled record partition or canonical record partition is incomplete or duplicated"
        )
    for split_name in ALL_SPLITS:
        rows = manifests[split_name]
        expected_order = [
            str(row["record_id"])
            for row in canonical_rows
            if assignment_by_group[str(row["group_id"])]["split"] == split_name
        ]
        if [str(row["record_id"]) for row in rows] != expected_order:
            raise SplitValidationError(f"{split_name} record ordering differs from canonical")
        for row in rows:
            if row["split"] != split_name:
                raise SplitValidationError(f"Derived row has wrong split in {split_name}")
            source = canonical_by_id[str(row["record_id"])]
            for column in RECORD_MANIFEST_COLUMNS:
                if column != "split" and row[column] != source[column]:
                    raise SplitValidationError(
                        f"Derived row differs from canonical field {column}: {row['record_id']}"
                    )

    labeled_derived = [row for name in LABELED_SPLITS for row in manifests[name]]
    if len(labeled_derived) != config.expected_labeled_records:
        raise SplitValidationError("Labeled record partition does not contain 1,154 rows")
    canonical_annotation_ids = _flatten_annotation_ids(canonical_train)
    derived_annotation_ids = _flatten_annotation_ids(labeled_derived)
    if len(derived_annotation_ids) != config.expected_source_annotations:
        raise SplitValidationError("Source annotation instance relationships were lost")
    if Counter(derived_annotation_ids) != Counter(canonical_annotation_ids):
        raise SplitValidationError("Annotation instance relationships differ from canonical")

    for identity_field, label in (
        ("group_id", "group_id"),
        ("physical_image_id", "physical_image_id"),
        ("image_sha256", "image hash"),
    ):
        identity_splits: dict[str, set[str]] = defaultdict(set)
        for split_name in ALL_SPLITS:
            for row in manifests[split_name]:
                identity_splits[str(row[identity_field])].add(split_name)
        if any(len(values) != 1 for values in identity_splits.values()):
            raise SplitValidationError(f"A {label} crosses splits")
    if any(row["dataset_partition"] != "test" for row in manifests[OFFICIAL_TEST]):
        raise SplitValidationError("Official test manifest contains labeled data")
    if any(
        row["dataset_partition"] != "train"
        for name in LABELED_SPLITS
        for row in manifests[name]
    ):
        raise SplitValidationError("Official test contamination entered labeled manifests")


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def split_schema_document(config: SplitConfig) -> dict[str, Any]:
    """Return the explicit group and derived-record schema contract."""

    group_schema = _group_schema()
    canonical_schema = canonical._pyarrow_schema()
    return {
        "schema_version": config.schema_version,
        "split_policy_version": config.policy_version,
        "allowed_split_values": list(ALL_SPLITS),
        "group_assignments": {
            "row_granularity": "one row per physical observation",
            "column_order": list(GROUP_ASSIGNMENT_COLUMNS),
            "fields": [
                {
                    "name": spec.name,
                    "logical_type": spec.logical_type,
                    "parquet_type": str(arrow_field.type),
                    "nullable": spec.nullable,
                    "description": spec.description,
                }
                for spec, arrow_field in zip(GROUP_FIELD_SPECS, group_schema)
            ],
        },
        "record_manifests": {
            "row_granularity": "one row per canonical Phase 1 record",
            "column_order": list(RECORD_MANIFEST_COLUMNS),
            "canonical_schema_preserved": True,
            "only_replaced_field": "split",
            "fields": [
                {
                    "name": spec.name,
                    "logical_type": spec.logical_type,
                    "parquet_type": str(arrow_field.type),
                    "nullable": spec.nullable,
                    "description": (
                        "Derived Phase 2 assignment; all other record fields are unchanged."
                        if spec.name == "split"
                        else spec.description
                    ),
                }
                for spec, arrow_field in zip(canonical.FIELD_SPECS, canonical_schema)
            ],
        },
        "aggregation_semantics": {
            "continuous_and_count_fields": "median across all independent annotation variants",
            "category_proportions": "sum category counts across variants divided by total instances across variants",
            "official_test_annotation_aggregates": "null and excluded from candidate scoring",
        },
    }


def _tree_file_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): canonical.sha256_file(path)
        for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file())
    }


def _load_and_verify_canonical(
    config: SplitConfig,
) -> tuple[list[dict[str, Any]], Mapping[str, Any], dict[str, str]]:
    if canonical.sha256_file(config.canonical_checksums_json) != config.expected_manifest_checksums_sha256:
        raise SplitValidationError("Canonical manifest checksum document differs from Phase 1 evidence")
    with config.canonical_checksums_json.open("r", encoding="utf-8") as handle:
        checksums = json.load(handle)
    with config.canonical_summary_json.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if checksums.get("hash_algorithm") != "sha256":
        raise SplitValidationError("Canonical checksum algorithm is not SHA-256")
    listed_outputs = _mapping(checksums.get("outputs"), "canonical outputs")
    required_phase1_outputs = set(canonical._REQUIRED_OUTPUT_NAMES.values()) - {"manifest_checksums.json"}
    if set(listed_outputs) != required_phase1_outputs:
        raise SplitValidationError("Canonical checksum output inventory changed")
    verified: dict[str, str] = {}
    for name, expected in sorted(listed_outputs.items()):
        path = config.canonical_dir / name
        actual = canonical.sha256_file(path)
        if actual != expected:
            raise SplitValidationError(f"Canonical Phase 1 checksum mismatch: {name}")
        verified[f"canonical/{name}"] = actual
    verified["canonical/manifest_checksums.json"] = config.expected_manifest_checksums_sha256
    gate = _mapping(summary.get("phase_gate"), "canonical phase_gate")
    if not bool(gate.get("canonical_manifest_passed")):
        raise SplitValidationError("Canonical Phase 1 gate did not pass")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Pinned pyarrow is mandatory for Phase 2") from exc
    table = pq.read_table(config.canonical_manifest_parquet)
    if not table.schema.equals(canonical._pyarrow_schema(), check_metadata=True):
        raise SplitValidationError("Canonical Parquet schema differs from Phase 1")
    rows = table.to_pylist()
    if len(rows) != config.expected_canonical_records:
        raise SplitValidationError("Canonical manifest row count is not 1,334")
    return rows, summary, verified


def _write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: canonical._csv_value(row[column]) for column in columns})


def _write_parquet(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    schema: Any,
    config: SplitConfig,
) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Pinned pyarrow is mandatory for Phase 2") from exc
    table = pa.Table.from_pylist(list(rows), schema=schema)
    compression = None if config.parquet_compression == "none" else config.parquet_compression
    pq.write_table(
        table,
        path,
        compression=compression,
        use_dictionary=False,
        write_statistics=True,
        version="2.6",
        data_page_version="1.0",
        use_deprecated_int96_timestamps=False,
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def _validate_tabular_roundtrip(
    csv_path: Path,
    parquet_path: Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    schema: Any,
) -> None:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != tuple(columns):
            raise SplitValidationError(f"CSV schema mismatch: {csv_path.name}")
        csv_rows = list(reader)
    expected_csv = [
        {column: canonical._csv_value(row[column]) for column in columns} for row in rows
    ]
    if csv_rows != expected_csv:
        raise SplitValidationError(f"CSV values/order mismatch: {csv_path.name}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Pinned pyarrow is mandatory for Phase 2") from exc
    table = pq.read_table(parquet_path)
    if not table.schema.equals(schema, check_metadata=True):
        raise SplitValidationError(f"Parquet schema mismatch: {parquet_path.name}")
    if table.to_pylist() != list(rows):
        raise SplitValidationError(f"Parquet values/order mismatch: {parquet_path.name}")


def _counts_summary(
    group_rows: Sequence[Mapping[str, Any]],
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    physical_counts = Counter(str(row["split"]) for row in group_rows)
    record_counts = {name: len(manifests[name]) for name in ALL_SPLITS}
    instance_counts = {
        name: sum(int(row["instance_count"] or 0) for row in manifests[name])
        for name in ALL_SPLITS
    }
    temporal_counts = {
        name: len(
            {
                str(row["temporal_cluster_60s_id"])
                for row in group_rows
                if row["split"] == name
            }
        )
        for name in ALL_SPLITS
    }
    category_counts = {
        name: {
            str(category_id): sum(
                int(row[f"category_{category_id}_count"] or 0)
                for row in manifests[name]
            )
            for category_id in range(1, 5)
        }
        for name in ALL_SPLITS
    }
    return {
        "physical_observations_by_split": dict(sorted(physical_counts.items())),
        "manifest_records_by_split": record_counts,
        "annotation_instances_by_split": instance_counts,
        "temporal_clusters_by_split": temporal_counts,
        "category_instances_by_split": category_counts,
        "labeled_manifest_records": sum(record_counts[name] for name in LABELED_SPLITS),
        "source_annotation_relationships": sum(instance_counts[name] for name in LABELED_SPLITS),
        "labeled_temporal_clusters": len(
            {
                str(row["temporal_cluster_60s_id"])
                for row in group_rows
                if row["dataset_partition"] == "train"
            }
        ),
        "combined_temporal_clusters": len(
            {str(row["temporal_cluster_60s_id"]) for row in group_rows}
        ),
    }


def _build_summary(
    config: SplitConfig,
    canonical_summary: Mapping[str, Any],
    group_rows: Sequence[Mapping[str, Any]],
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    selection_metadata: Mapping[str, Any],
    input_sha256: Mapping[str, str],
) -> dict[str, Any]:
    counts = _counts_summary(group_rows, manifests)
    physical = counts["physical_observations_by_split"]
    validation_fraction = physical[VALIDATION] / config.expected_eligible_groups
    quarantine_groups = sorted(
        str(row["group_id"]) for row in group_rows if row["split"] == QUARANTINE
    )
    quarantine_clusters = sorted(
        str(row["temporal_cluster_60s_id"])
        for row in group_rows
        if row["split"] == QUARANTINE
    )
    return {
        "phase": 2,
        "schema_version": config.schema_version,
        "split_policy_version": config.policy_version,
        "seed": config.seed,
        "purpose": "one internal leakage-safe development split; not an official Kaggle split",
        "counts": counts,
        "eligible_labeled_physical_observations": config.expected_eligible_groups,
        "validation_fraction": validation_fraction,
        "target_validation_fraction": config.target_validation_fraction,
        "validation_fraction_bounds": [
            config.min_validation_fraction,
            config.max_validation_fraction,
        ],
        "quarantine": {
            "physical_group_count": len(quarantine_groups),
            "group_ids": quarantine_groups,
            "temporal_cluster_ids": quarantine_clusters,
            "raw_files_moved_deleted_renamed_or_modified": False,
            "future_final_retraining_policy": "deferred pending organizer clarification",
        },
        "selection": dict(selection_metadata),
        "distribution_balance": distribution_balance_summary(group_rows),
        "input_sha256": dict(sorted(input_sha256.items())),
        "canonical_phase1": {
            "manifest_records": int(
                _mapping(canonical_summary.get("counts"), "canonical counts")[
                    "combined_manifest_records"
                ]
            ),
            "immutable": True,
        },
        "validation": {
            "canonical_checksums_verified": True,
            "complete_labeled_record_partition": True,
            "all_annotation_variants_preserved": True,
            "all_source_annotation_relationships_preserved": True,
            "group_ids_do_not_cross_splits": True,
            "physical_image_ids_do_not_cross_splits": True,
            "image_hashes_do_not_cross_splits": True,
            "development_temporal_clusters_do_not_cross_splits": True,
            "official_test_isolated": True,
            "test_connected_train_groups_quarantined": True,
            "csv_parquet_values_schema_and_order_match": True,
            "deterministic_twin_build_verified": config.verify_reproducible_build,
            "raw_snapshot_unchanged": True,
            "canonical_artifacts_unchanged": True,
            "no_phase3_or_model_artifacts": True,
        },
        "phase_gate": {
            "grouped_split_passed": True,
            "phase3_started": False,
        },
    }


def _write_artifact_set(
    staging_dir: Path,
    config: SplitConfig,
    group_rows: Sequence[Mapping[str, Any]],
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    summary: Mapping[str, Any],
    schema_document: Mapping[str, Any],
    input_sha256: Mapping[str, str],
) -> dict[str, str]:
    targets = {key: staging_dir / name for key, name in config.output_names.items()}
    group_schema = _group_schema()
    record_schema = canonical._pyarrow_schema()
    _write_csv(targets["group_assignments_csv"], group_rows, GROUP_ASSIGNMENT_COLUMNS)
    _write_parquet(targets["group_assignments_parquet"], group_rows, group_schema, config)
    for split_name, (csv_key, parquet_key) in _MANIFEST_OUTPUT_KEYS.items():
        rows = manifests[split_name]
        _write_csv(targets[csv_key], rows, RECORD_MANIFEST_COLUMNS)
        _write_parquet(targets[parquet_key], rows, record_schema, config)
    _write_json(targets["summary_json"], summary)
    _write_json(targets["schema_json"], schema_document)

    _validate_tabular_roundtrip(
        targets["group_assignments_csv"],
        targets["group_assignments_parquet"],
        group_rows,
        GROUP_ASSIGNMENT_COLUMNS,
        group_schema,
    )
    for split_name, (csv_key, parquet_key) in _MANIFEST_OUTPUT_KEYS.items():
        _validate_tabular_roundtrip(
            targets[csv_key],
            targets[parquet_key],
            manifests[split_name],
            RECORD_MANIFEST_COLUMNS,
            record_schema,
        )

    output_hashes_without_self = {
        config.output_names[key]: canonical.sha256_file(targets[key])
        for key in sorted(targets)
        if key != "checksums_json"
    }
    checksums = {
        "schema_version": config.schema_version,
        "split_policy_version": config.policy_version,
        "hash_algorithm": "sha256",
        "inputs": dict(sorted(input_sha256.items())),
        "outputs": output_hashes_without_self,
        "self_checksum_included": False,
        "self_checksum_note": "split_checksums.json is excluded to avoid recursion",
    }
    _write_json(targets["checksums_json"], checksums)
    return {
        name: canonical.sha256_file(staging_dir / name)
        for name in sorted(config.output_names.values())
    }


def _publish(staging_dir: Path, config: SplitConfig) -> tuple[Path, ...]:
    published: list[Path] = []
    for name in sorted(config.output_names.values()):
        source = staging_dir / name
        destination = config.output_dir / name
        if not source.is_file():
            raise SplitValidationError(f"Staged split artifact is missing: {name}")
        os.replace(source, destination)
        published.append(destination)
    return tuple(published)


def _validate_no_phase3_artifacts(config: SplitConfig) -> None:
    for directory in (
        config.project_root / "data_processed" / "yolo26",
        config.project_root / "data_processed" / "mask2former",
        config.project_root / "experiments" / "yolo26s_baseline",
        config.project_root / "experiments" / "mask2former_baseline",
    ):
        if directory.exists():
            unexpected = [
                path
                for path in directory.rglob("*")
                if path.is_file() and path.name != ".gitkeep"
            ]
            if unexpected:
                raise SplitValidationError(f"Prohibited Phase 3 artifact exists: {unexpected[0]}")
    prohibited_suffixes = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}
    prohibited_directories = {
        "checkpoints",
        "weights",
        "predictions",
        "submissions",
        "runs",
        "wandb",
        "mlruns",
        "lightning_logs",
        "tensorboard",
        "outputs",
    }
    excluded_roots = {
        config.project_root / ".git",
        config.project_root / "solar-env",
        config.raw_root,
    }
    for path in config.project_root.rglob("*"):
        if any(_is_relative_to(path, root) for root in excluded_roots):
            continue
        if path.is_dir() and path.name.casefold() in prohibited_directories:
            raise SplitValidationError(f"Prohibited Phase 3 output directory exists: {path}")
        if path.is_file() and path.suffix.casefold() in prohibited_suffixes:
            raise SplitValidationError(f"Prohibited model artifact exists: {path}")


def build_grouped_split(config: SplitConfig | str | Path) -> SplitBuildResult:
    """Build, validate, twin-check, and publish the single Phase 2 split."""

    if not isinstance(config, SplitConfig):
        config = load_split_config(config)
    else:
        _validate_config(config)
    LOGGER.info("Starting Phase 2 grouped split from %s", config.config_path)
    LOGGER.info("Phase 1 canonical evidence is immutable: %s", config.canonical_dir)

    canonical_before = _tree_file_hashes(config.canonical_dir)
    canonical_rows, canonical_summary, canonical_hashes = _load_and_verify_canonical(config)
    raw_before = canonical.snapshot_tree(config.raw_root)
    raw_digest = canonical.snapshot_digest(raw_before)
    expected_raw_digest = str(_mapping(canonical_summary.get("raw"), "canonical raw")["snapshot_sha256"])
    if raw_digest != expected_raw_digest:
        raise SplitValidationError("Raw snapshot differs from committed Phase 1 evidence")
    _validate_no_phase3_artifacts(config)

    group_summaries = build_physical_group_summaries(canonical_rows, config)
    group_rows, selection_metadata = select_grouped_assignments(group_summaries, config)
    manifests = derive_record_manifests(canonical_rows, group_rows, config)
    validate_split_outputs(config, canonical_rows, group_rows, manifests)

    input_sha256 = {
        **canonical_hashes,
        "raw_snapshot": raw_digest,
    }
    summary = _build_summary(
        config,
        canonical_summary,
        group_rows,
        manifests,
        selection_metadata,
        input_sha256,
    )
    schema_document = split_schema_document(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    unexpected_existing = [
        path.name
        for path in config.output_dir.iterdir()
        if path.is_file()
        and path.name != ".gitkeep"
        and path.name not in set(config.output_names.values())
    ]
    if unexpected_existing:
        raise SplitValidationError(
            "Unauthorized file already exists in splits/: " + ", ".join(sorted(unexpected_existing))
        )

    with tempfile.TemporaryDirectory(prefix=".phase2-split-a-", dir=config.output_dir.parent) as first_temp:
        first_dir = Path(first_temp)
        first_hashes = _write_artifact_set(
            first_dir,
            config,
            group_rows,
            manifests,
            summary,
            schema_document,
            input_sha256,
        )
        if config.verify_reproducible_build:
            with tempfile.TemporaryDirectory(prefix=".phase2-split-b-", dir=config.output_dir.parent) as second_temp:
                second_hashes = _write_artifact_set(
                    Path(second_temp),
                    config,
                    group_rows,
                    manifests,
                    summary,
                    schema_document,
                    input_sha256,
                )
                if first_hashes != second_hashes:
                    raise SplitValidationError("Two identical Phase 2 builds produced different checksums")

        if canonical.snapshot_tree(config.raw_root) != raw_before:
            raise SplitValidationError("A raw file changed during Phase 2")
        if _tree_file_hashes(config.canonical_dir) != canonical_before:
            raise SplitValidationError("A canonical Phase 1 artifact changed during Phase 2")
        generated = _publish(first_dir, config)

    _validate_no_phase3_artifacts(config)
    if _tree_file_hashes(config.canonical_dir) != canonical_before:
        raise SplitValidationError("Canonical evidence changed during publication")
    LOGGER.info(
        "Phase 2 split passed: train=%d validation=%d quarantine=%d official_test=%d",
        summary["counts"]["physical_observations_by_split"][DEVELOPMENT_TRAIN],
        summary["counts"]["physical_observations_by_split"][VALIDATION],
        summary["counts"]["physical_observations_by_split"][QUARANTINE],
        summary["counts"]["physical_observations_by_split"][OFFICIAL_TEST],
    )
    return SplitBuildResult(
        summary=summary,
        generated_files=generated,
        output_sha256=first_hashes,
        raw_unchanged=True,
        canonical_unchanged=True,
    )


__all__ = [
    "ALL_SPLITS",
    "DEVELOPMENT_TRAIN",
    "GROUP_ASSIGNMENT_COLUMNS",
    "GROUP_FIELD_SPECS",
    "LABELED_SPLITS",
    "OFFICIAL_TEST",
    "QUARANTINE",
    "RECORD_MANIFEST_COLUMNS",
    "SplitBuildResult",
    "SplitConfig",
    "SplitValidationError",
    "VALIDATION",
    "build_grouped_split",
    "build_physical_group_summaries",
    "derive_record_manifests",
    "distribution_balance_summary",
    "load_split_config",
    "select_grouped_assignments",
    "split_schema_document",
    "validate_split_outputs",
]
