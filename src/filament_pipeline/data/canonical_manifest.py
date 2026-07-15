"""Build the deterministic Phase 1 canonical dataset manifest.

The canonical train manifest has one row per source COCO ``images`` record,
not one row per JPEG.  Independent annotation variants therefore remain
separate while ``group_id`` supplies the physical-observation identity needed
by the later leakage-safe split phase.  Test access is limited to integrity
and file metadata; no test masks or content statistics are produced here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import re
import statistics
import tempfile
import tomllib
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

LOGGER = logging.getLogger("filament_pipeline.phase1")

TRAIN_PARTITION = "train"
TEST_PARTITION = "test"
_BATCH_ID_PATTERN = re.compile(r"^(?P<batch>[0-9]{6})-(?P<stem>.+)$")
_TEMPORAL_CLUSTER_PATTERN = re.compile(r"^TC-[0-9]{4}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_OUTPUT_NAMES: Mapping[str, str] = {
    "train_csv": "train_manifest.csv",
    "train_parquet": "train_manifest.parquet",
    "test_csv": "test_manifest.csv",
    "test_parquet": "test_manifest.parquet",
    "combined_csv": "canonical_manifest.csv",
    "combined_parquet": "canonical_manifest.parquet",
    "schema_json": "manifest_schema.json",
    "summary_json": "manifest_summary.json",
    "checksums_json": "manifest_checksums.json",
}


class ManifestValidationError(ValueError):
    """A fatal Phase 1 source, evidence, schema, or boundary violation."""


@dataclass(frozen=True)
class FieldSpec:
    """One ordered field in the canonical manifest schema."""

    name: str
    logical_type: str
    nullable: bool
    description: str


FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec("record_id", "string", False, "Globally unique deterministic manifest row ID."),
    FieldSpec("dataset_partition", "string", False, "Source partition: train or test."),
    FieldSpec("source_coco_image_id", "string", True, "Original COCO images.id; null for test."),
    FieldSpec("source_record_index", "int64", True, "Zero-based index in source COCO images; null for test."),
    FieldSpec("physical_image_id", "string", False, "Stable physical-JPEG ID derived from normalized stem."),
    FieldSpec("group_id", "string", False, "Unicode-normalized, case-folded physical filename stem."),
    FieldSpec("annotation_set_id", "string", True, "Stable independent annotation-variant ID; null for test."),
    FieldSpec("annotation_batch_id", "string", True, "Supported six-digit COCO ID prefix; null for test/unsupported IDs."),
    FieldSpec("original_filename", "string", False, "Filename exactly as supplied by the source."),
    FieldSpec("normalized_filename", "string", False, "NFC-normalized, case-folded filename."),
    FieldSpec("image_relative_path", "string", False, "POSIX image path relative to immutable raw root."),
    FieldSpec("annotation_source_relative_path", "string", True, "POSIX COCO JSON path relative to immutable raw root; null for test."),
    FieldSpec("source_annotation_ids", "json_string", True, "Sorted source annotation IDs encoded as a JSON array; null for test."),
    FieldSpec("image_sha256", "string", False, "SHA-256 of the physical JPEG."),
    FieldSpec("capture_timestamp", "timestamp_us", False, "Naive source capture timestamp at second precision."),
    FieldSpec("capture_date", "date32", False, "Calendar date derived from capture_timestamp."),
    FieldSpec("source_site_suffix", "string", True, "Filename suffix following the fourteen-digit timestamp, when derivable."),
    FieldSpec("width", "int32", False, "Image width in pixels."),
    FieldSpec("height", "int32", False, "Image height in pixels."),
    FieldSpec("image_mode", "string", False, "Image mode carried forward from Phase 0 integrity evidence."),
    FieldSpec("image_format", "string", False, "Image format carried forward from Phase 0 integrity evidence."),
    FieldSpec("instance_count", "int32", True, "Number of source instances; null for test."),
    FieldSpec("populated_category_count", "int32", True, "Number of categories populated in this annotation set; null for test."),
    FieldSpec("category_1_count", "int32", True, "Source category 1 instance count; null for test."),
    FieldSpec("category_2_count", "int32", True, "Source category 2 instance count; null for test."),
    FieldSpec("category_3_count", "int32", True, "Source category 3 instance count; null for test."),
    FieldSpec("category_4_count", "int32", True, "Source category 4 instance count; null for test."),
    FieldSpec("total_polygon_count", "int32", True, "Number of source polygon rings; null for test."),
    FieldSpec("total_polygon_vertex_count", "int64", True, "Total vertices in source polygon rings; null for test."),
    FieldSpec("total_foreground_area_from_annotations", "float64", True, "Sum of stored source instance areas; null for test."),
    FieldSpec("foreground_fraction_from_annotations", "float64", True, "Stored-area sum divided by image area; null for test."),
    FieldSpec("minimum_instance_area", "float64", True, "Minimum stored source instance area; null for test."),
    FieldSpec("maximum_instance_area", "float64", True, "Maximum stored source instance area; null for test."),
    FieldSpec("median_instance_area", "float64", True, "Median stored source instance area; null for test."),
    FieldSpec("has_repeated_annotation_variants", "bool", True, "Whether the train physical JPEG has multiple annotation records; null for test."),
    FieldSpec("annotation_variant_count", "int32", True, "Number of train annotation records for the JPEG; null for test."),
    FieldSpec("temporal_cluster_60s_id", "string", False, "Deterministic Phase 0 connected-component ID at 60 seconds."),
    FieldSpec("is_temporally_connected_to_test", "bool", False, "True only for members of a cluster spanning train and test."),
    FieldSpec("split", "string", False, "Unassigned for train; official_test for test."),
)

MANIFEST_COLUMNS: tuple[str, ...] = tuple(field.name for field in FIELD_SPECS)

TEST_FORBIDDEN_CONTENT_FIELDS: tuple[str, ...] = (
    "source_coco_image_id",
    "source_record_index",
    "annotation_set_id",
    "annotation_batch_id",
    "annotation_source_relative_path",
    "source_annotation_ids",
    "instance_count",
    "populated_category_count",
    "category_1_count",
    "category_2_count",
    "category_3_count",
    "category_4_count",
    "total_polygon_count",
    "total_polygon_vertex_count",
    "total_foreground_area_from_annotations",
    "foreground_fraction_from_annotations",
    "minimum_instance_area",
    "maximum_instance_area",
    "median_instance_area",
    "has_repeated_annotation_variants",
    "annotation_variant_count",
)


@dataclass(frozen=True)
class KnownTemporalPair:
    """A required cross-partition pair confirmed during Phase 0."""

    train_filename: str
    test_filename: str
    delta_seconds: int


@dataclass(frozen=True)
class ManifestConfig:
    """Resolved Phase 1 configuration with strict phase-boundary paths."""

    config_path: Path
    project_root: Path
    raw_root: Path
    train_images_dir: Path
    test_images_dir: Path
    annotation_path: Path
    phase0_summary_path: Path
    file_inventory_path: Path
    image_checksums_path: Path
    observation_groups_path: Path
    annotation_agreement_path: Path
    temporal_pairs_path: Path
    canonical_dir: Path
    output_names: Mapping[str, str]
    seed: int
    schema_version: int
    hash_algorithm: str
    expected_train_records: int
    expected_train_physical_observations: int
    expected_test_records: int
    expected_source_annotations: int
    expected_annotation_variants: int
    expected_total_polygons: int
    expected_total_polygon_vertices: int
    expected_total_stored_area: float
    expected_repeated_train_rows: int
    expected_variant_count_rows: Mapping[int, int]
    expected_populated_category_rows: Mapping[int, int]
    expected_cross_temporal_pairs: int
    expected_temporal_clusters: int
    expected_singleton_temporal_clusters: int
    expected_two_member_temporal_clusters: int
    expected_cross_temporal_cluster_ids: tuple[str, ...]
    expected_temporal_mapping_sha256: str
    temporal_window_seconds: int
    train_split_value: str
    test_split_value: str
    preserve_annotation_variants: bool
    allow_test_content_fields: bool
    verify_reproducible_build: bool
    parquet_compression: str
    known_cross_temporal_pairs: tuple[KnownTemporalPair, ...]

    @property
    def output_paths(self) -> dict[str, Path]:
        """Return all required canonical artifact paths keyed by role."""

        return {key: self.canonical_dir / name for key, name in self.output_names.items()}


@dataclass(frozen=True)
class ManifestBuildResult:
    """Successful Phase 1 build result."""

    summary: Mapping[str, Any]
    generated_files: tuple[Path, ...]
    output_sha256: Mapping[str, str]
    raw_unchanged: bool

    @property
    def passed_phase1_gate(self) -> bool:
        """Whether the completed build satisfied the Phase 1 gate."""

        return self.raw_unchanged and bool(
            self.summary.get("phase_gate", {}).get("canonical_manifest_passed", False)
        )


@dataclass(frozen=True)
class _Evidence:
    summary: Mapping[str, Any]
    image_rows: Mapping[tuple[str, str], Mapping[str, str]]
    inventory_rows: Mapping[str, Mapping[str, str]]
    group_rows: Mapping[str, Mapping[str, str]]
    agreement_rows: tuple[Mapping[str, str], ...]
    temporal_pairs: tuple[Mapping[str, Any], ...]
    cross_temporal_clusters: frozenset[str]
    input_sha256: Mapping[str, str]


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestValidationError(f"{label} must be a table/object")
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


def load_manifest_config(path: str | Path) -> ManifestConfig:
    """Load and validate Phase 1 TOML without writing any files."""

    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        payload = tomllib.load(handle)

    project = _mapping(payload.get("project"), "[project]")
    evidence = _mapping(payload.get("phase0_evidence"), "[phase0_evidence]")
    manifest = _mapping(payload.get("manifest"), "[manifest]")
    outputs = _mapping(payload.get("outputs"), "[outputs]")

    project_root = _resolve(config_path.parent, str(project.get("project_root", "..")))
    raw_root = _resolve(project_root, str(project["raw_root"]))
    canonical_dir = _resolve(project_root, str(outputs["canonical_dir"]))
    output_names = {
        key: str(outputs.get(key, default))
        for key, default in _REQUIRED_OUTPUT_NAMES.items()
    }
    if len(set(output_names.values())) != len(output_names):
        raise ManifestValidationError("Phase 1 output filenames must be unique")
    for role, name in output_names.items():
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ManifestValidationError(f"outputs.{role} must be a plain filename")

    raw_pairs = manifest.get("known_cross_temporal_pairs", [])
    if not isinstance(raw_pairs, list):
        raise ManifestValidationError("manifest.known_cross_temporal_pairs must be an array")
    known_pairs: list[KnownTemporalPair] = []
    for index, item in enumerate(raw_pairs):
        row = _mapping(item, f"manifest.known_cross_temporal_pairs[{index}]")
        known_pairs.append(
            KnownTemporalPair(
                train_filename=str(row["train_filename"]),
                test_filename=str(row["test_filename"]),
                delta_seconds=int(row["delta_seconds"]),
            )
        )

    config = ManifestConfig(
        config_path=config_path,
        project_root=project_root,
        raw_root=raw_root,
        train_images_dir=_resolve(project_root, str(project["train_images"])),
        test_images_dir=_resolve(project_root, str(project["test_images"])),
        annotation_path=_resolve(project_root, str(project["annotation_json"])),
        phase0_summary_path=_resolve(project_root, str(evidence["summary"])),
        file_inventory_path=_resolve(project_root, str(evidence["file_inventory"])),
        image_checksums_path=_resolve(project_root, str(evidence["image_checksums"])),
        observation_groups_path=_resolve(project_root, str(evidence["observation_groups"])),
        annotation_agreement_path=_resolve(project_root, str(evidence["annotation_agreement"])),
        temporal_pairs_path=_resolve(project_root, str(evidence["temporal_pairs"])),
        canonical_dir=canonical_dir,
        output_names=output_names,
        seed=int(project.get("seed", 2026)),
        schema_version=int(manifest.get("schema_version", 1)),
        hash_algorithm=str(manifest.get("hash_algorithm", "sha256")).lower(),
        expected_train_records=int(manifest["expected_train_records"]),
        expected_train_physical_observations=int(manifest["expected_train_physical_observations"]),
        expected_test_records=int(manifest["expected_test_records"]),
        expected_source_annotations=int(manifest["expected_source_annotations"]),
        expected_annotation_variants=int(manifest["expected_annotation_variants"]),
        expected_total_polygons=int(manifest["expected_total_polygons"]),
        expected_total_polygon_vertices=int(manifest["expected_total_polygon_vertices"]),
        expected_total_stored_area=float(manifest["expected_total_stored_area"]),
        expected_repeated_train_rows=int(manifest["expected_repeated_train_rows"]),
        expected_variant_count_rows={
            count: int(manifest[f"expected_variant_count_{count}_rows"])
            for count in (1, 2, 3)
        },
        expected_populated_category_rows={
            count: int(manifest[f"expected_populated_category_{count}_rows"])
            for count in (1, 2, 3)
        },
        expected_cross_temporal_pairs=int(manifest["expected_cross_temporal_pairs"]),
        expected_temporal_clusters=int(manifest["expected_temporal_clusters"]),
        expected_singleton_temporal_clusters=int(manifest["expected_singleton_temporal_clusters"]),
        expected_two_member_temporal_clusters=int(manifest["expected_two_member_temporal_clusters"]),
        expected_cross_temporal_cluster_ids=tuple(
            str(value) for value in manifest["expected_cross_temporal_cluster_ids"]
        ),
        expected_temporal_mapping_sha256=str(manifest["expected_temporal_mapping_sha256"]),
        temporal_window_seconds=int(manifest["temporal_window_seconds"]),
        train_split_value=str(manifest["train_split_value"]),
        test_split_value=str(manifest["test_split_value"]),
        preserve_annotation_variants=bool(manifest["preserve_annotation_variants"]),
        allow_test_content_fields=bool(manifest["allow_test_content_fields"]),
        verify_reproducible_build=bool(manifest.get("verify_reproducible_build", True)),
        parquet_compression=str(manifest.get("parquet_compression", "zstd")),
        known_cross_temporal_pairs=tuple(known_pairs),
    )
    _validate_config(config)
    return config


def _validate_config(config: ManifestConfig) -> None:
    required_inputs = (
        config.raw_root,
        config.train_images_dir,
        config.test_images_dir,
        config.annotation_path,
        config.phase0_summary_path,
        config.file_inventory_path,
        config.image_checksums_path,
        config.observation_groups_path,
        config.annotation_agreement_path,
        config.temporal_pairs_path,
    )
    missing = [str(path) for path in required_inputs if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing Phase 1 input(s): " + ", ".join(missing))
    if not _is_relative_to(config.train_images_dir, config.raw_root):
        raise ManifestValidationError("Train images must be inside the immutable raw root")
    if not _is_relative_to(config.test_images_dir, config.raw_root):
        raise ManifestValidationError("Test images must be inside the immutable raw root")
    if not _is_relative_to(config.annotation_path, config.raw_root):
        raise ManifestValidationError("Source annotations must be inside the immutable raw root")
    if _is_relative_to(config.canonical_dir, config.raw_root):
        raise ManifestValidationError("Canonical outputs must not be written under the raw root")
    if config.canonical_dir == config.project_root:
        raise ManifestValidationError("Canonical outputs require a dedicated directory")
    if dict(config.output_names) != dict(_REQUIRED_OUTPUT_NAMES):
        raise ManifestValidationError("Phase 1 requires the canonical artifact filenames")
    for path in config.output_paths.values():
        if _is_relative_to(path, config.raw_root):
            raise ManifestValidationError(f"Generated file would be under raw root: {path}")
        if path.parent != config.canonical_dir:
            raise ManifestValidationError(f"Generated file escapes canonical directory: {path}")
    if config.train_split_value != "unassigned":
        raise ManifestValidationError("Phase 1 requires train split='unassigned'")
    if config.test_split_value != "official_test":
        raise ManifestValidationError("Phase 1 requires test split='official_test'")
    if not config.preserve_annotation_variants:
        raise ManifestValidationError("Phase 1 requires preserve_annotation_variants=true")
    if config.allow_test_content_fields:
        raise ManifestValidationError("Phase 1 requires allow_test_content_fields=false")
    if not config.verify_reproducible_build:
        raise ManifestValidationError("Phase 1 requires verify_reproducible_build=true")
    if config.hash_algorithm != "sha256":
        raise ManifestValidationError("Phase 1 requires hash_algorithm='sha256'")
    if config.temporal_window_seconds != 60:
        raise ManifestValidationError("Phase 1 temporal clustering must use the Phase 0 60-second policy")
    if config.expected_cross_temporal_pairs != len(config.known_cross_temporal_pairs):
        raise ManifestValidationError("Configured known cross-pair count is inconsistent")
    if config.expected_cross_temporal_pairs != len(config.expected_cross_temporal_cluster_ids):
        raise ManifestValidationError("Configured cross temporal-cluster count is inconsistent")
    if not _SHA256_PATTERN.fullmatch(config.expected_temporal_mapping_sha256):
        raise ManifestValidationError("Configured temporal mapping digest is invalid")
    if config.expected_singleton_temporal_clusters + config.expected_two_member_temporal_clusters != config.expected_temporal_clusters:
        raise ManifestValidationError("Configured temporal-cluster size counts are inconsistent")
    if any(pair.delta_seconds > config.temporal_window_seconds for pair in config.known_cross_temporal_pairs):
        raise ManifestValidationError("Known temporal-pair delta exceeds configured window")
    if config.parquet_compression not in {"zstd", "snappy", "gzip", "brotli", "none"}:
        raise ManifestValidationError("Unsupported deterministic Parquet compression")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 of a file using bounded memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_tree(root: Path) -> dict[str, dict[str, Any]]:
    """Hash every regular file under ``root`` in deterministic path order."""

    snapshot: dict[str, dict[str, Any]] = {}
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = path.relative_to(root).as_posix()
        snapshot[relative] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return snapshot


def snapshot_digest(snapshot: Mapping[str, Mapping[str, Any]]) -> str:
    """Reproduce the Phase 0 deterministic raw-tree digest."""

    payload = "".join(
        f"{name}\0{item['size_bytes']}\0{item['sha256']}\n"
        for name, item in sorted(snapshot.items())
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalize_filename(file_name: str) -> str:
    """Return the source filename normalized to NFC and case-folded."""

    return unicodedata.normalize("NFC", Path(file_name).name).casefold()


def stable_group_id(file_name: str) -> str:
    """Return the stable physical-observation group ID."""

    return unicodedata.normalize("NFC", Path(file_name).stem).casefold()


def stable_physical_image_id(file_name: str) -> str:
    """Return a namespaced stable physical-JPEG identifier."""

    return f"physical:{stable_group_id(file_name)}"


def stable_record_id(
    dataset_partition: str,
    *,
    source_coco_image_id: str | None = None,
    original_filename: str | None = None,
) -> str:
    """Return a global row ID that does not depend on manifest row order."""

    if dataset_partition == TRAIN_PARTITION:
        if not source_coco_image_id:
            raise ManifestValidationError("Train record IDs require source_coco_image_id")
        return f"train:{source_coco_image_id}"
    if dataset_partition == TEST_PARTITION:
        if not original_filename:
            raise ManifestValidationError("Test record IDs require original_filename")
        return f"official_test:{stable_group_id(original_filename)}"
    raise ManifestValidationError(f"Unsupported dataset partition: {dataset_partition}")


def stable_annotation_set_id(source_coco_image_id: str) -> str:
    """Return the stable ID for one independent source annotation variant."""

    if not source_coco_image_id:
        raise ManifestValidationError("annotation_set_id requires a COCO image ID")
    return f"annotation_set:{source_coco_image_id}"


def extract_annotation_batch_id(source_coco_image_id: str, file_name: str) -> str | None:
    """Extract a six-digit batch prefix only when the source ID supports it."""

    match = _BATCH_ID_PATTERN.fullmatch(source_coco_image_id)
    if match is None:
        return None
    expected_stem = unicodedata.normalize("NFC", Path(file_name).stem)
    actual_stem = unicodedata.normalize("NFC", match.group("stem"))
    return match.group("batch") if actual_stem == expected_stem else None


def parse_capture_timestamp(file_name: str) -> datetime | None:
    """Parse the leading fourteen-digit capture timestamp from a filename."""

    prefix = Path(file_name).stem[:14]
    if len(prefix) != 14 or not prefix.isdigit():
        return None
    try:
        return datetime.strptime(prefix, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def extract_source_site_suffix(file_name: str) -> str | None:
    """Return the filename suffix after the timestamp when derivable."""

    stem = unicodedata.normalize("NFC", Path(file_name).stem)
    if len(stem) <= 14 or not stem[:14].isdigit():
        return None
    suffix = stem[14:]
    return suffix or None


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ManifestValidationError(f"CSV has no header: {path}")
        return [dict(row) for row in reader]


def _load_phase0_evidence(config: ManifestConfig) -> _Evidence:
    with config.phase0_summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if not isinstance(summary, Mapping):
        raise ManifestValidationError("Phase 0 summary must be a JSON object")
    gate = _mapping(summary.get("phase_gate"), "Phase 0 phase_gate")
    raw_summary = _mapping(summary.get("raw"), "Phase 0 raw")
    coco_summary = _mapping(summary.get("coco"), "Phase 0 coco")
    images_summary = _mapping(summary.get("images"), "Phase 0 images")
    temporal_summary = _mapping(summary.get("temporal_pairs"), "Phase 0 temporal_pairs")
    if int(summary.get("phase", -1)) != 0:
        raise ManifestValidationError("Phase 0 summary has an unexpected phase number")
    if not bool(gate.get("dataset_integrity_passed")) or int(gate.get("fatal_issue_count", -1)) != 0:
        raise ManifestValidationError("Phase 0 dataset integrity gate did not pass")
    if not bool(raw_summary.get("unchanged")):
        raise ManifestValidationError("Phase 0 did not confirm raw-data immutability")
    expected_summary_counts = {
        "COCO image records": (int(coco_summary.get("image_records", -1)), config.expected_train_records),
        "physical train observations": (
            int(coco_summary.get("observation_groups", -1)),
            config.expected_train_physical_observations,
        ),
        "source annotations": (int(coco_summary.get("annotations", -1)), config.expected_source_annotations),
        "train images": (int(images_summary.get("train", -1)), config.expected_train_physical_observations),
        "test images": (int(images_summary.get("test", -1)), config.expected_test_records),
        "cross temporal pairs": (
            int(temporal_summary.get("cross_train_test", -1)),
            config.expected_cross_temporal_pairs,
        ),
    }
    mismatches = [label for label, (actual, expected) in expected_summary_counts.items() if actual != expected]
    if mismatches:
        raise ManifestValidationError("Phase 0 summary count mismatch: " + ", ".join(mismatches))
    expected_raw_digest = str(raw_summary.get("snapshot_sha256", ""))
    if not _SHA256_PATTERN.fullmatch(expected_raw_digest):
        raise ManifestValidationError("Phase 0 raw snapshot digest is missing or invalid")

    checksum_rows = _read_csv(config.image_checksums_path)
    image_rows: dict[tuple[str, str], Mapping[str, str]] = {}
    for row in checksum_rows:
        partition = row.get("split", "")
        file_name = row.get("file_name", "")
        key = (partition, file_name)
        if partition not in {TRAIN_PARTITION, TEST_PARTITION} or not file_name:
            raise ManifestValidationError("Invalid Phase 0 image-checksum identity")
        if key in image_rows:
            raise ManifestValidationError(f"Duplicate Phase 0 image-checksum row: {key}")
        if not _SHA256_PATTERN.fullmatch(row.get("sha256", "")):
            raise ManifestValidationError(f"Invalid Phase 0 image checksum: {key}")
        if not _TEMPORAL_CLUSTER_PATTERN.fullmatch(row.get("temporal_cluster_id", "")):
            raise ManifestValidationError(f"Invalid Phase 0 temporal cluster: {key}")
        image_rows[key] = row
    if sum(key[0] == TRAIN_PARTITION for key in image_rows) != config.expected_train_physical_observations:
        raise ManifestValidationError("Phase 0 train image-checksum row count is not 707")
    if sum(key[0] == TEST_PARTITION for key in image_rows) != config.expected_test_records:
        raise ManifestValidationError("Phase 0 test image-checksum row count is not 180")

    temporal_mapping_payload = "".join(
        f"{partition}\t{file_name}\t{row['temporal_cluster_id']}\n"
        for (partition, file_name), row in sorted(image_rows.items())
    ).encode("utf-8")
    temporal_mapping_digest = hashlib.sha256(temporal_mapping_payload).hexdigest()
    if temporal_mapping_digest != config.expected_temporal_mapping_sha256:
        raise ManifestValidationError("Phase 0 temporal-cluster mapping digest changed")
    temporal_cluster_sizes = Counter(
        str(row["temporal_cluster_id"]) for row in image_rows.values()
    )
    if len(temporal_cluster_sizes) != config.expected_temporal_clusters:
        raise ManifestValidationError("Phase 0 temporal-cluster count changed")
    if sum(size == 1 for size in temporal_cluster_sizes.values()) != config.expected_singleton_temporal_clusters:
        raise ManifestValidationError("Phase 0 singleton temporal-cluster count changed")
    if sum(size == 2 for size in temporal_cluster_sizes.values()) != config.expected_two_member_temporal_clusters:
        raise ManifestValidationError("Phase 0 two-member temporal-cluster count changed")
    if any(size not in {1, 2} for size in temporal_cluster_sizes.values()):
        raise ManifestValidationError("Phase 0 temporal-cluster membership is unexpected")

    inventory_list = _read_csv(config.file_inventory_path)
    inventory_rows: dict[str, Mapping[str, str]] = {}
    for row in inventory_list:
        relative_path = row.get("relative_path", "")
        if not relative_path or relative_path in inventory_rows:
            raise ManifestValidationError(f"Invalid/duplicate Phase 0 inventory path: {relative_path!r}")
        inventory_rows[relative_path] = row
    image_inventory_rows = [row for row in inventory_rows.values() if row.get("kind") == "image"]
    annotation_inventory_rows = [row for row in inventory_rows.values() if row.get("kind") == "annotation"]
    if len(image_inventory_rows) != len(image_rows) or len(annotation_inventory_rows) != 1:
        raise ManifestValidationError("Phase 0 file inventory has unexpected row counts")
    for key, row in image_rows.items():
        inventory = inventory_rows.get(str(row["relative_path"]))
        if inventory is None or inventory.get("kind") != "image":
            raise ManifestValidationError(f"Image is missing from Phase 0 file inventory: {key}")
        expected_inventory = {
            "split": key[0],
            "size_bytes": str(row["size_bytes"]),
            "sha256": str(row["sha256"]),
            "capture_time": str(row["capture_time"]),
        }
        if any(inventory.get(name) != value for name, value in expected_inventory.items()):
            raise ManifestValidationError(f"Phase 0 inventory/checksum evidence differs for {key}")
        if inventory.get("decode_ok") != "True":
            raise ManifestValidationError(f"Phase 0 did not decode source image successfully: {key}")

    group_rows_list = _read_csv(config.observation_groups_path)
    group_rows: dict[str, Mapping[str, str]] = {}
    for row in group_rows_list:
        group_id = row.get("group_id", "")
        if not group_id or group_id in group_rows:
            raise ManifestValidationError(f"Invalid/duplicate Phase 0 group row: {group_id!r}")
        group_rows[group_id] = row
    if len(group_rows) != config.expected_train_physical_observations:
        raise ManifestValidationError("Phase 0 observation-group count is not 707")

    agreement_rows = tuple(_read_csv(config.annotation_agreement_path))
    expected_agreements = int(_mapping(summary.get("agreement"), "Phase 0 agreement").get("pairwise_comparisons", -1))
    if len(agreement_rows) != expected_agreements:
        raise ManifestValidationError("Phase 0 annotation-agreement row count changed")
    for row in agreement_rows:
        if row.get("group_id", "") not in group_rows:
            raise ManifestValidationError("Annotation-agreement row references an unknown group")

    pair_rows_raw = _read_csv(config.temporal_pairs_path)
    temporal_pairs: list[Mapping[str, Any]] = []
    cross_clusters: set[str] = set()
    seen_pairs: set[tuple[str, str, str, str]] = set()
    for row in pair_rows_raw:
        relation = row.get("relation", "")
        key_a = (row.get("split_a", ""), row.get("file_name_a", ""))
        key_b = (row.get("split_b", ""), row.get("file_name_b", ""))
        if key_a not in image_rows or key_b not in image_rows:
            raise ManifestValidationError("Temporal pair references an unknown Phase 0 image")
        identity = (key_a[0], key_a[1], key_b[0], key_b[1])
        if identity in seen_pairs:
            raise ManifestValidationError("Duplicate Phase 0 temporal pair")
        seen_pairs.add(identity)
        delta = int(row.get("delta_seconds", "-1"))
        if delta < 0 or delta > config.temporal_window_seconds:
            raise ManifestValidationError("Phase 0 temporal pair is outside the 60-second window")
        cluster_a = image_rows[key_a]["temporal_cluster_id"]
        cluster_b = image_rows[key_b]["temporal_cluster_id"]
        if cluster_a != cluster_b:
            raise ManifestValidationError("Temporal-pair endpoints have different Phase 0 cluster IDs")
        if row.get("capture_time_a") != image_rows[key_a].get("capture_time"):
            raise ManifestValidationError("Temporal-pair capture_time_a differs from checksum evidence")
        if row.get("capture_time_b") != image_rows[key_b].get("capture_time"):
            raise ManifestValidationError("Temporal-pair capture_time_b differs from checksum evidence")
        if relation == "cross_train_test":
            if key_a[0] != TRAIN_PARTITION or key_b[0] != TEST_PARTITION:
                raise ManifestValidationError("Cross temporal evidence must store train as A and test as B")
            cross_clusters.add(cluster_a)
        elif relation == "within_train":
            if {key_a[0], key_b[0]} != {TRAIN_PARTITION}:
                raise ManifestValidationError("within_train evidence has the wrong partition")
        elif relation == "within_test":
            if {key_a[0], key_b[0]} != {TEST_PARTITION}:
                raise ManifestValidationError("within_test evidence has the wrong partition")
        else:
            raise ManifestValidationError(f"Unknown Phase 0 temporal relation: {relation}")
        temporal_pairs.append({**row, "delta_seconds": delta})

    actual_cross = {
        (str(row["file_name_a"]), str(row["file_name_b"]), int(row["delta_seconds"]))
        for row in temporal_pairs
        if row["relation"] == "cross_train_test"
    }
    required_cross = {
        (pair.train_filename, pair.test_filename, pair.delta_seconds)
        for pair in config.known_cross_temporal_pairs
    }
    if actual_cross != required_cross:
        raise ManifestValidationError("The three required Phase 0 cross-set temporal pairs changed")
    if len(cross_clusters) != config.expected_cross_temporal_pairs:
        raise ManifestValidationError("Required cross-set temporal clusters were merged or lost")
    if set(cross_clusters) != set(config.expected_cross_temporal_cluster_ids):
        raise ManifestValidationError("Required cross-set temporal cluster IDs changed")

    evidence_paths = {
        "phase0_summary": config.phase0_summary_path,
        "phase0_file_inventory": config.file_inventory_path,
        "phase0_image_checksums": config.image_checksums_path,
        "phase0_observation_groups": config.observation_groups_path,
        "phase0_annotation_agreement": config.annotation_agreement_path,
        "phase0_temporal_pairs": config.temporal_pairs_path,
    }
    return _Evidence(
        summary=summary,
        image_rows=image_rows,
        inventory_rows=inventory_rows,
        group_rows=group_rows,
        agreement_rows=agreement_rows,
        temporal_pairs=tuple(temporal_pairs),
        cross_temporal_clusters=frozenset(cross_clusters),
        input_sha256={name: sha256_file(path) for name, path in evidence_paths.items()},
    )


def _project_relative(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError as exc:
        raise ManifestValidationError(f"Input path is outside project root: {path}") from exc


def _load_physical_metadata(
    config: ManifestConfig,
    evidence: _Evidence,
    raw_snapshot: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    metadata: dict[tuple[str, str], dict[str, Any]] = {}
    hashes_to_names: dict[str, set[str]] = defaultdict(set)
    for key, row in sorted(evidence.image_rows.items()):
        partition, file_name = key
        raw_relative = str(row["relative_path"])
        image_path = (config.raw_root / raw_relative).resolve()
        expected_dir = config.train_images_dir if partition == TRAIN_PARTITION else config.test_images_dir
        if image_path.parent != expected_dir:
            raise ManifestValidationError(f"Phase 0 image path is outside its source partition: {raw_relative}")
        if image_path.name != file_name:
            raise ManifestValidationError(f"Phase 0 filename/path mismatch: {file_name}")
        snapshot_row = raw_snapshot.get(raw_relative)
        if snapshot_row is None:
            raise ManifestValidationError(f"Source image missing from raw snapshot: {raw_relative}")
        if snapshot_row["sha256"] != row["sha256"]:
            raise ManifestValidationError(f"Source image changed since Phase 0: {raw_relative}")
        if int(snapshot_row["size_bytes"]) != int(row["size_bytes"]):
            raise ManifestValidationError(f"Source image size changed since Phase 0: {raw_relative}")
        inventory = evidence.inventory_rows.get(raw_relative)
        if inventory is None:
            raise ManifestValidationError(f"Source image missing from Phase 0 inventory: {raw_relative}")
        try:
            width = int(inventory["width"])
            height = int(inventory["height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ManifestValidationError(f"Invalid Phase 0 dimensions for {raw_relative}") from exc
        image_mode = str(inventory.get("mode", ""))
        image_format = str(inventory.get("format", ""))
        if width <= 0 or height <= 0 or not image_mode or not image_format:
            raise ManifestValidationError(f"Incomplete Phase 0 image metadata for {raw_relative}")
        capture = datetime.fromisoformat(str(row["capture_time"]))
        file_capture = parse_capture_timestamp(file_name)
        if file_capture is None or capture != file_capture:
            raise ManifestValidationError(f"Capture timestamp mismatch for {file_name}")
        group_id = stable_group_id(file_name)
        metadata[key] = {
            "file_name": file_name,
            "normalized_filename": normalize_filename(file_name),
            "path": image_path,
            "relative_path": raw_relative,
            "raw_relative_path": raw_relative,
            "sha256": str(row["sha256"]),
            "capture_timestamp": capture,
            "capture_date": capture.date(),
            "source_site_suffix": extract_source_site_suffix(file_name),
            "width": int(width),
            "height": int(height),
            "image_mode": image_mode,
            "image_format": image_format,
            "group_id": group_id,
            "physical_image_id": stable_physical_image_id(file_name),
            "temporal_cluster_60s_id": str(row["temporal_cluster_id"]),
            "is_temporally_connected_to_test": str(row["temporal_cluster_id"])
            in evidence.cross_temporal_clusters,
        }
        hashes_to_names[str(row["sha256"])].add(file_name)

    different_name_hashes = [
        {"image_sha256": digest, "filenames": sorted(names)}
        for digest, names in sorted(hashes_to_names.items())
        if len(names) > 1
    ]
    return metadata, different_name_hashes


def _annotation_rings(segmentation: Any, annotation_id: str) -> list[list[Any]]:
    if not isinstance(segmentation, list) or not segmentation:
        raise ManifestValidationError(f"Annotation {annotation_id} has no polygon segmentation")
    if not all(isinstance(ring, list) for ring in segmentation):
        raise ManifestValidationError(f"Annotation {annotation_id} has unsupported segmentation encoding")
    rings = list(segmentation)
    for ring in rings:
        if len(ring) < 6 or len(ring) % 2:
            raise ManifestValidationError(f"Annotation {annotation_id} has invalid polygon coordinates")
    return rings


def _ordered_row(values: Mapping[str, Any]) -> dict[str, Any]:
    missing = [column for column in MANIFEST_COLUMNS if column not in values]
    extras = sorted(set(values) - set(MANIFEST_COLUMNS))
    if missing or extras:
        raise ManifestValidationError(f"Manifest row schema mismatch; missing={missing}, extras={extras}")
    return {column: values[column] for column in MANIFEST_COLUMNS}


def _load_coco(config: ManifestConfig) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    with config.annotation_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ManifestValidationError("Source COCO annotation must be a JSON object")
    images = payload.get("images")
    annotations = payload.get("annotations")
    categories = payload.get("categories")
    if not isinstance(images, list) or not all(isinstance(row, Mapping) for row in images):
        raise ManifestValidationError("Source COCO images must be an object array")
    if not isinstance(annotations, list) or not all(isinstance(row, Mapping) for row in annotations):
        raise ManifestValidationError("Source COCO annotations must be an object array")
    if not isinstance(categories, list) or not all(isinstance(row, Mapping) for row in categories):
        raise ManifestValidationError("Source COCO categories must be an object array")
    return images, annotations, categories


def _build_train_rows(
    config: ManifestConfig,
    evidence: _Evidence,
    metadata: Mapping[tuple[str, str], Mapping[str, Any]],
    image_records: Sequence[Mapping[str, Any]],
    annotations: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], set[str]]:
    record_ids = [str(row.get("id", "")) for row in image_records]
    if any(not record_id for record_id in record_ids) or len(set(record_ids)) != len(record_ids):
        raise ManifestValidationError("Source COCO image IDs are missing or duplicated")
    record_id_set = set(record_ids)
    annotations_by_image: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    source_annotation_ids: set[str] = set()
    for annotation in annotations:
        annotation_id = str(annotation.get("id", ""))
        image_id = str(annotation.get("image_id", ""))
        if not annotation_id or annotation_id in source_annotation_ids:
            raise ManifestValidationError("Source annotation IDs are missing or duplicated")
        if image_id not in record_id_set:
            raise ManifestValidationError(f"Annotation {annotation_id} references an unknown image record")
        source_annotation_ids.add(annotation_id)
        annotations_by_image[image_id].append(annotation)

    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in image_records:
        groups[stable_group_id(str(record.get("file_name", "")))].append(record)
    if len(groups) != config.expected_train_physical_observations:
        raise ManifestValidationError("Unique train physical group count is not 707")

    annotation_source_relative = config.annotation_path.relative_to(config.raw_root).as_posix()
    rows: list[dict[str, Any]] = []
    for source_index, record in enumerate(image_records):
        source_id = str(record["id"])
        file_name = str(record.get("file_name", ""))
        physical = metadata.get((TRAIN_PARTITION, file_name))
        if physical is None:
            raise ManifestValidationError(f"COCO record references a missing train image: {file_name}")
        group_id = stable_group_id(file_name)
        batch_id = extract_annotation_batch_id(source_id, file_name)
        source_annotations = annotations_by_image.get(source_id, [])
        category_counts = Counter(int(annotation.get("category_id", -1)) for annotation in source_annotations)
        if any(category_id not in {1, 2, 3, 4} for category_id in category_counts):
            raise ManifestValidationError(f"Unsupported category ID in COCO record {source_id}")
        areas: list[float] = []
        polygon_count = 0
        vertex_count = 0
        annotation_ids: list[str] = []
        for annotation in source_annotations:
            annotation_id = str(annotation["id"])
            try:
                area = float(annotation["area"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ManifestValidationError(f"Annotation {annotation_id} has invalid area") from exc
            if not math.isfinite(area) or area < 0:
                raise ManifestValidationError(f"Annotation {annotation_id} has invalid area")
            rings = _annotation_rings(annotation.get("segmentation"), annotation_id)
            areas.append(area)
            polygon_count += len(rings)
            vertex_count += sum(len(ring) // 2 for ring in rings)
            annotation_ids.append(annotation_id)
        total_area = float(sum(areas))
        width, height = int(record.get("width", -1)), int(record.get("height", -1))
        source_capture_raw = str(record.get("date_captured", ""))
        try:
            source_capture = datetime.fromisoformat(source_capture_raw)
        except ValueError as exc:
            raise ManifestValidationError(f"COCO record {source_id} has invalid date_captured") from exc
        consistency = {
            "width": (width, physical["width"]),
            "height": (height, physical["height"]),
            "capture_timestamp": (source_capture, physical["capture_timestamp"]),
        }
        bad = [name for name, pair in consistency.items() if pair[0] != pair[1]]
        if bad:
            raise ManifestValidationError(f"COCO/physical metadata mismatch for {source_id}: {', '.join(bad)}")

        values = {
            "record_id": stable_record_id(TRAIN_PARTITION, source_coco_image_id=source_id),
            "dataset_partition": TRAIN_PARTITION,
            "source_coco_image_id": source_id,
            "source_record_index": int(source_index),
            "physical_image_id": physical["physical_image_id"],
            "group_id": group_id,
            "annotation_set_id": stable_annotation_set_id(source_id),
            "annotation_batch_id": batch_id,
            "original_filename": file_name,
            "normalized_filename": physical["normalized_filename"],
            "image_relative_path": physical["relative_path"],
            "annotation_source_relative_path": annotation_source_relative,
            "source_annotation_ids": json.dumps(sorted(annotation_ids), ensure_ascii=False, separators=(",", ":")),
            "image_sha256": physical["sha256"],
            "capture_timestamp": physical["capture_timestamp"],
            "capture_date": physical["capture_date"],
            "source_site_suffix": physical["source_site_suffix"],
            "width": width,
            "height": height,
            "image_mode": physical["image_mode"],
            "image_format": physical["image_format"],
            "instance_count": len(source_annotations),
            "populated_category_count": sum(category_counts.get(category_id, 0) > 0 for category_id in (1, 2, 3, 4)),
            "category_1_count": category_counts.get(1, 0),
            "category_2_count": category_counts.get(2, 0),
            "category_3_count": category_counts.get(3, 0),
            "category_4_count": category_counts.get(4, 0),
            "total_polygon_count": polygon_count,
            "total_polygon_vertex_count": vertex_count,
            "total_foreground_area_from_annotations": total_area,
            "foreground_fraction_from_annotations": total_area / (width * height),
            "minimum_instance_area": min(areas) if areas else None,
            "maximum_instance_area": max(areas) if areas else None,
            "median_instance_area": float(statistics.median(areas)) if areas else None,
            "has_repeated_annotation_variants": len(groups[group_id]) > 1,
            "annotation_variant_count": len(groups[group_id]),
            "temporal_cluster_60s_id": physical["temporal_cluster_60s_id"],
            "is_temporally_connected_to_test": physical["is_temporally_connected_to_test"],
            "split": config.train_split_value,
        }
        rows.append(_ordered_row(values))

    rows.sort(
        key=lambda row: (
            str(row["group_id"]),
            str(row["annotation_batch_id"] or ""),
            str(row["source_coco_image_id"]),
            str(row["record_id"]),
        )
    )
    return rows, source_annotation_ids


def _build_test_rows(
    config: ManifestConfig,
    metadata: Mapping[tuple[str, str], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (partition, file_name), physical in sorted(metadata.items()):
        if partition != TEST_PARTITION:
            continue
        values = {
            "record_id": stable_record_id(TEST_PARTITION, original_filename=file_name),
            "dataset_partition": TEST_PARTITION,
            "source_coco_image_id": None,
            "source_record_index": None,
            "physical_image_id": physical["physical_image_id"],
            "group_id": physical["group_id"],
            "annotation_set_id": None,
            "annotation_batch_id": None,
            "original_filename": file_name,
            "normalized_filename": physical["normalized_filename"],
            "image_relative_path": physical["relative_path"],
            "annotation_source_relative_path": None,
            "source_annotation_ids": None,
            "image_sha256": physical["sha256"],
            "capture_timestamp": physical["capture_timestamp"],
            "capture_date": physical["capture_date"],
            "source_site_suffix": physical["source_site_suffix"],
            "width": physical["width"],
            "height": physical["height"],
            "image_mode": physical["image_mode"],
            "image_format": physical["image_format"],
            "instance_count": None,
            "populated_category_count": None,
            "category_1_count": None,
            "category_2_count": None,
            "category_3_count": None,
            "category_4_count": None,
            "total_polygon_count": None,
            "total_polygon_vertex_count": None,
            "total_foreground_area_from_annotations": None,
            "foreground_fraction_from_annotations": None,
            "minimum_instance_area": None,
            "maximum_instance_area": None,
            "median_instance_area": None,
            "has_repeated_annotation_variants": None,
            "annotation_variant_count": None,
            "temporal_cluster_60s_id": physical["temporal_cluster_60s_id"],
            "is_temporally_connected_to_test": physical["is_temporally_connected_to_test"],
            "split": config.test_split_value,
        }
        rows.append(_ordered_row(values))
    rows.sort(key=lambda row: (str(row["group_id"]), str(row["record_id"])))
    return rows


def _validate_phase0_group_rows(
    evidence: _Evidence,
    train_rows: Sequence[Mapping[str, Any]],
) -> None:
    manifest_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in train_rows:
        manifest_groups[str(row["group_id"])].append(row)
    if set(manifest_groups) != set(evidence.group_rows):
        raise ManifestValidationError("Manifest physical groups differ from Phase 0 evidence")
    for group_id, rows in manifest_groups.items():
        evidence_row = evidence.group_rows[group_id]
        try:
            evidence_record_ids = sorted(str(value) for value in json.loads(evidence_row["record_ids"]))
            evidence_batch_ids = sorted(str(value) for value in json.loads(evidence_row["annotation_batch_ids"]))
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ManifestValidationError(f"Malformed Phase 0 group evidence: {group_id}") from exc
        manifest_record_ids = sorted(str(row["source_coco_image_id"]) for row in rows)
        manifest_batch_ids = sorted(str(row["annotation_batch_id"]) for row in rows if row["annotation_batch_id"])
        if manifest_record_ids != evidence_record_ids:
            raise ManifestValidationError(f"Source annotation variant lost/added in group {group_id}")
        if manifest_batch_ids != evidence_batch_ids:
            raise ManifestValidationError(f"Annotation batch IDs differ from Phase 0 in group {group_id}")
        if len(rows) != int(evidence_row["record_count"]):
            raise ManifestValidationError(f"Annotation variant count differs in group {group_id}")
        first = rows[0]
        expected_values = {
            "original_filename": evidence_row["file_name"],
            "image_sha256": evidence_row["sha256"],
            "width": int(evidence_row["width"]),
            "height": int(evidence_row["height"]),
            "capture_timestamp": datetime.fromisoformat(evidence_row["capture_time"]),
            "temporal_cluster_60s_id": evidence_row["temporal_cluster_id"],
        }
        for name, expected in expected_values.items():
            if first[name] != expected or any(row[name] != first[name] for row in rows):
                raise ManifestValidationError(f"Group {group_id} has inconsistent {name}")
        consistency_fields = (
            "normalized_filename",
            "image_relative_path",
            "physical_image_id",
            "source_site_suffix",
            "image_mode",
            "image_format",
        )
        for name in consistency_fields:
            if any(row[name] != first[name] for row in rows):
                raise ManifestValidationError(f"Group {group_id} has inconsistent {name}")


def validate_manifest_rows(
    config: ManifestConfig,
    evidence: _Evidence,
    train_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
    image_records: Sequence[Mapping[str, Any]],
    source_annotation_ids: set[str],
) -> None:
    """Apply all fatal row-, grouping-, leakage-, and phase-boundary checks."""

    if len(train_rows) != config.expected_train_records:
        raise ManifestValidationError("Train manifest row count is not 1,154")
    if len({row["group_id"] for row in train_rows}) != config.expected_train_physical_observations:
        raise ManifestValidationError("Unique train physical group count is not 707")
    if len(test_rows) != config.expected_test_records:
        raise ManifestValidationError("Test manifest row count is not 180")
    if len({row["group_id"] for row in test_rows}) != config.expected_test_records:
        raise ManifestValidationError("Unique test physical group count is not 180")
    if len({row["physical_image_id"] for row in test_rows}) != config.expected_test_records:
        raise ManifestValidationError("Unique test physical-image ID count is not 180")
    source_ids = [str(record["id"]) for record in image_records]
    manifested_source_ids = [str(row["source_coco_image_id"]) for row in train_rows]
    if Counter(manifested_source_ids) != Counter(source_ids):
        raise ManifestValidationError("A train COCO image record was omitted or duplicated")
    annotation_set_ids = [str(row["annotation_set_id"]) for row in train_rows]
    if len(annotation_set_ids) != config.expected_annotation_variants or len(set(annotation_set_ids)) != len(annotation_set_ids):
        raise ManifestValidationError("An independent annotation variant was lost or duplicated")
    manifested_annotation_ids: list[str] = []
    for row in train_rows:
        values = json.loads(str(row["source_annotation_ids"]))
        if not isinstance(values, list):
            raise ManifestValidationError("source_annotation_ids must encode an array")
        manifested_annotation_ids.extend(str(value) for value in values)
    if Counter(manifested_annotation_ids) != Counter(source_annotation_ids):
        raise ManifestValidationError("Source instance annotation relationships were not preserved")
    if len(source_annotation_ids) != config.expected_source_annotations:
        raise ManifestValidationError("Source annotation count is not 8,199")

    combined = list(train_rows) + list(test_rows)
    record_ids = [str(row["record_id"]) for row in combined]
    if len(record_ids) != len(set(record_ids)):
        raise ManifestValidationError("Manifest record_id values are not globally unique")
    source_index_by_id = {
        str(record["id"]): index for index, record in enumerate(image_records)
    }
    for row in train_rows:
        source_id = str(row["source_coco_image_id"])
        file_name = str(row["original_filename"])
        expected_identity = {
            "record_id": stable_record_id(
                TRAIN_PARTITION, source_coco_image_id=source_id
            ),
            "source_record_index": source_index_by_id[source_id],
            "group_id": stable_group_id(file_name),
            "physical_image_id": stable_physical_image_id(file_name),
            "annotation_set_id": stable_annotation_set_id(source_id),
            "annotation_batch_id": extract_annotation_batch_id(source_id, file_name),
        }
        if any(row[field] != value for field, value in expected_identity.items()):
            raise ManifestValidationError(
                f"Train row has unstable derived identity: {row['record_id']}"
            )
    for row in test_rows:
        file_name = str(row["original_filename"])
        expected_identity = {
            "record_id": stable_record_id(
                TEST_PARTITION, original_filename=file_name
            ),
            "group_id": stable_group_id(file_name),
            "physical_image_id": stable_physical_image_id(file_name),
        }
        if any(row[field] != value for field, value in expected_identity.items()):
            raise ManifestValidationError(
                f"Test row has unstable derived identity: {row['record_id']}"
            )
    for row in combined:
        if tuple(row.keys()) != MANIFEST_COLUMNS:
            raise ManifestValidationError("Manifest column order/schema differs between rows")
    if any(row["split"] != config.train_split_value for row in train_rows):
        raise ManifestValidationError("Phase 1 assigned a train/validation split")
    if any(row["split"] != config.test_split_value for row in test_rows):
        raise ManifestValidationError("Official test split labels are invalid")
    forbidden_assignments = {"train", "training", "validation", "valid", "val"}
    if any(str(row["split"]).casefold() in forbidden_assignments for row in combined):
        raise ManifestValidationError("Phase 1 must not assign train or validation labels")
    for row in test_rows:
        populated = [field for field in TEST_FORBIDDEN_CONTENT_FIELDS if row[field] is not None]
        if populated:
            raise ManifestValidationError(
                f"Test row {row['record_id']} contains forbidden fields: {', '.join(populated)}"
            )

    train_names = {str(row["original_filename"]) for row in train_rows}
    test_names = {str(row["original_filename"]) for row in test_rows}
    if train_names & test_names:
        raise ManifestValidationError("Exact train/test filenames overlap")
    train_hashes = {str(row["image_sha256"]) for row in train_rows}
    test_hashes = {str(row["image_sha256"]) for row in test_rows}
    if train_hashes & test_hashes:
        raise ManifestValidationError("Train/test image hashes overlap")
    train_timestamps = {row["capture_timestamp"] for row in train_rows}
    test_timestamps = {row["capture_timestamp"] for row in test_rows}
    if train_timestamps & test_timestamps:
        raise ManifestValidationError("Train/test capture timestamps overlap")
    _validate_phase0_group_rows(evidence, train_rows)

    affected_train = {
        str(row["original_filename"])
        for row in train_rows
        if bool(row["is_temporally_connected_to_test"])
    }
    affected_test = {
        str(row["original_filename"])
        for row in test_rows
        if bool(row["is_temporally_connected_to_test"])
    }
    required_train = {pair.train_filename for pair in config.known_cross_temporal_pairs}
    required_test = {pair.test_filename for pair in config.known_cross_temporal_pairs}
    if affected_train != required_train or affected_test != required_test:
        raise ManifestValidationError("Cross-set temporal connection flags are missing or overinclusive")
    for pair in config.known_cross_temporal_pairs:
        train_clusters = {
            str(row["temporal_cluster_60s_id"])
            for row in train_rows
            if row["original_filename"] == pair.train_filename
        }
        test_clusters = {
            str(row["temporal_cluster_60s_id"])
            for row in test_rows
            if row["original_filename"] == pair.test_filename
        }
        if len(train_clusters) != 1 or train_clusters != test_clusters:
            raise ManifestValidationError("A required cross-set temporal pair lost its shared cluster")

    aggregate_checks = {
        "total source polygon count": (
            sum(int(row["total_polygon_count"]) for row in train_rows),
            config.expected_total_polygons,
        ),
        "total polygon vertex count": (
            sum(int(row["total_polygon_vertex_count"]) for row in train_rows),
            config.expected_total_polygon_vertices,
        ),
        "repeated train manifest rows": (
            sum(bool(row["has_repeated_annotation_variants"]) for row in train_rows),
            config.expected_repeated_train_rows,
        ),
        "temporally connected train rows": (
            sum(bool(row["is_temporally_connected_to_test"]) for row in train_rows),
            config.expected_cross_temporal_pairs,
        ),
        "temporally connected test rows": (
            sum(bool(row["is_temporally_connected_to_test"]) for row in test_rows),
            config.expected_cross_temporal_pairs,
        ),
    }
    bad_aggregates = [
        label for label, (actual, expected) in aggregate_checks.items() if actual != expected
    ]
    total_stored_area = math.fsum(
        float(row["total_foreground_area_from_annotations"]) for row in train_rows
    )
    if not math.isclose(total_stored_area, config.expected_total_stored_area, rel_tol=0.0, abs_tol=1.0e-9):
        bad_aggregates.append("total stored annotation area")
    variant_distribution = Counter(int(row["annotation_variant_count"]) for row in train_rows)
    if dict(sorted(variant_distribution.items())) != dict(config.expected_variant_count_rows):
        bad_aggregates.append("annotation variant-count row distribution")
    populated_distribution = Counter(int(row["populated_category_count"]) for row in train_rows)
    if dict(sorted(populated_distribution.items())) != dict(config.expected_populated_category_rows):
        bad_aggregates.append("populated-category row distribution")
    phase0_category_rows = _mapping(
        _mapping(evidence.summary.get("coco"), "Phase 0 coco").get("category_counts"),
        "Phase 0 category_counts",
    )
    for category_id in (1, 2, 3, 4):
        category_summary = _mapping(
            phase0_category_rows.get(str(category_id)),
            f"Phase 0 category {category_id}",
        )
        actual = sum(int(row[f"category_{category_id}_count"]) for row in train_rows)
        if actual != int(category_summary.get("count", -1)):
            bad_aggregates.append(f"category {category_id} instance total")
    if bad_aggregates:
        raise ManifestValidationError(
            "Canonical manifest aggregate mismatch: " + ", ".join(bad_aggregates)
        )


def _pyarrow_schema() -> Any:
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise RuntimeError(
            "Parquet support is mandatory for Phase 1; install the pinned pyarrow dependency"
        ) from exc
    types = {
        "string": pa.string(),
        "json_string": pa.string(),
        "int32": pa.int32(),
        "int64": pa.int64(),
        "float64": pa.float64(),
        "bool": pa.bool_(),
        "timestamp_us": pa.timestamp("us"),
        "date32": pa.date32(),
    }
    return pa.schema(
        [pa.field(field.name, types[field.logical_type], nullable=field.nullable) for field in FIELD_SPECS]
    )


def manifest_schema_document(config: ManifestConfig) -> dict[str, Any]:
    """Return the deterministic, human- and machine-readable schema document."""

    parquet_schema = _pyarrow_schema()
    fields = []
    for spec, arrow_field in zip(FIELD_SPECS, parquet_schema):
        fields.append(
            {
                "name": spec.name,
                "logical_type": spec.logical_type,
                "parquet_type": str(arrow_field.type),
                "nullable": spec.nullable,
                "description": spec.description,
            }
        )
    return {
        "schema_version": config.schema_version,
        "row_granularity": {
            "train": "one row per source COCO images record (independent annotation variant)",
            "test": "one metadata-only row per official test physical JPEG",
        },
        "column_order": list(MANIFEST_COLUMNS),
        "fields": fields,
        "allowed_values": {
            "dataset_partition": [TRAIN_PARTITION, TEST_PARTITION],
            "split": [config.train_split_value, config.test_split_value],
        },
        "test_forbidden_content_fields": list(TEST_FORBIDDEN_CONTENT_FIELDS),
        "area_semantics": (
            "Annotation area fields use stored source COCO instance area values; "
            "no annotations are merged, rasterized, repaired, or reconciled."
        ),
    }


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_value(row[column]) for column in MANIFEST_COLUMNS})


def _write_parquet(path: Path, rows: Sequence[Mapping[str, Any]], config: ManifestConfig) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Parquet support is mandatory for Phase 1; install the pinned pyarrow dependency"
        ) from exc
    table = pa.Table.from_pylist(list(rows), schema=_pyarrow_schema())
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
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def _validate_csv_roundtrip(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ManifestValidationError(f"CSV schema mismatch: {path.name}")
        actual = list(reader)
    expected = [{column: _csv_value(row[column]) for column in MANIFEST_COLUMNS} for row in rows]
    if actual != expected:
        raise ManifestValidationError(f"CSV content/order mismatch: {path.name}")


def _validate_parquet_roundtrip(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to validate mandatory Parquet outputs") from exc
    table = pq.read_table(path)
    if not table.schema.equals(_pyarrow_schema(), check_metadata=True):
        raise ManifestValidationError(f"Parquet schema mismatch: {path.name}")
    if table.to_pylist() != list(rows):
        raise ManifestValidationError(f"Parquet content/order mismatch: {path.name}")


def _write_artifact_set(
    staging_dir: Path,
    config: ManifestConfig,
    train_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
    schema_document: Mapping[str, Any],
    summary: Mapping[str, Any],
    input_sha256: Mapping[str, str],
) -> dict[str, str]:
    combined_rows = list(train_rows) + list(test_rows)
    targets = {key: staging_dir / name for key, name in config.output_names.items()}
    _write_csv(targets["train_csv"], train_rows)
    _write_parquet(targets["train_parquet"], train_rows, config)
    _write_csv(targets["test_csv"], test_rows)
    _write_parquet(targets["test_parquet"], test_rows, config)
    _write_csv(targets["combined_csv"], combined_rows)
    _write_parquet(targets["combined_parquet"], combined_rows, config)
    _write_json(targets["schema_json"], schema_document)
    _write_json(targets["summary_json"], summary)

    _validate_csv_roundtrip(targets["train_csv"], train_rows)
    _validate_csv_roundtrip(targets["test_csv"], test_rows)
    _validate_csv_roundtrip(targets["combined_csv"], combined_rows)
    _validate_parquet_roundtrip(targets["train_parquet"], train_rows)
    _validate_parquet_roundtrip(targets["test_parquet"], test_rows)
    _validate_parquet_roundtrip(targets["combined_parquet"], combined_rows)

    output_hashes_without_self = {
        config.output_names[key]: sha256_file(targets[key])
        for key in sorted(targets)
        if key != "checksums_json"
    }
    checksums_document = {
        "schema_version": config.schema_version,
        "hash_algorithm": "sha256",
        "inputs": dict(sorted(input_sha256.items())),
        "outputs": output_hashes_without_self,
        "self_checksum_included": False,
        "self_checksum_note": "manifest_checksums.json is intentionally excluded to avoid recursion",
    }
    _write_json(targets["checksums_json"], checksums_document)
    return {name: sha256_file(staging_dir / name) for name in sorted(config.output_names.values())}


def _publish_artifacts(staging_dir: Path, config: ManifestConfig) -> tuple[Path, ...]:
    generated: list[Path] = []
    for name in sorted(config.output_names.values()):
        source = staging_dir / name
        destination = config.canonical_dir / name
        if not source.is_file():
            raise ManifestValidationError(f"Staged artifact is missing: {name}")
        os.replace(source, destination)
        generated.append(destination)
    return tuple(generated)


def _evidence_hashes_unchanged(config: ManifestConfig, expected: Mapping[str, str]) -> bool:
    paths = {
        "phase0_summary": config.phase0_summary_path,
        "phase0_file_inventory": config.file_inventory_path,
        "phase0_image_checksums": config.image_checksums_path,
        "phase0_observation_groups": config.observation_groups_path,
        "phase0_annotation_agreement": config.annotation_agreement_path,
        "phase0_temporal_pairs": config.temporal_pairs_path,
    }
    return all(sha256_file(path) == expected[name] for name, path in paths.items())


def build_canonical_manifest(config: ManifestConfig | str | Path) -> ManifestBuildResult:
    """Build, validate, reproducibility-check, and atomically publish Phase 1.

    Fatal validation failures raise :class:`ManifestValidationError` before
    publication.  The immutable raw tree is hashed before and after staging,
    while two independently written artifact sets must be byte-identical when
    reproducibility verification is enabled.
    """

    if not isinstance(config, ManifestConfig):
        config = load_manifest_config(config)
    else:
        _validate_config(config)
    LOGGER.info("Starting Phase 1 canonical manifest build from %s", config.config_path)
    LOGGER.info("Raw root is immutable by policy: %s", config.raw_root)

    evidence = _load_phase0_evidence(config)
    raw_before = snapshot_tree(config.raw_root)
    raw_digest = snapshot_digest(raw_before)
    expected_raw_digest = str(_mapping(evidence.summary["raw"], "Phase 0 raw")["snapshot_sha256"])
    if raw_digest != expected_raw_digest:
        raise ManifestValidationError("Raw dataset differs from the Phase 0 source-of-truth snapshot")
    annotation_relative = config.annotation_path.relative_to(config.raw_root).as_posix()
    annotation_snapshot = raw_before.get(annotation_relative)
    if annotation_snapshot is None:
        raise ManifestValidationError("Source annotation JSON is missing from the raw snapshot")

    physical_metadata, duplicate_hashes_different_filenames = _load_physical_metadata(
        config, evidence, raw_before
    )
    image_records, annotations, categories = _load_coco(config)
    train_rows, source_annotation_ids = _build_train_rows(
        config, evidence, physical_metadata, image_records, annotations
    )
    test_rows = _build_test_rows(config, physical_metadata)
    validate_manifest_rows(
        config,
        evidence,
        train_rows,
        test_rows,
        image_records,
        source_annotation_ids,
    )

    category_names = {
        str(int(category["id"])): str(category.get("name", "")) for category in categories
    }
    category_totals = {
        str(category_id): sum(int(row[f"category_{category_id}_count"]) for row in train_rows)
        for category_id in (1, 2, 3, 4)
    }
    variant_count_distribution = Counter(
        int(row["annotation_variant_count"]) for row in train_rows
    )
    populated_category_distribution = Counter(
        int(row["populated_category_count"]) for row in train_rows
    )
    physical_rows = {
        str(row["physical_image_id"]): row for row in [*train_rows, *test_rows]
    }
    temporal_cluster_sizes = Counter(
        str(row["temporal_cluster_60s_id"]) for row in physical_rows.values()
    )
    total_stored_area = math.fsum(
        float(row["total_foreground_area_from_annotations"]) for row in train_rows
    )
    input_sha256 = {
        **evidence.input_sha256,
        "raw_snapshot": raw_digest,
        "source_annotation_json": str(annotation_snapshot["sha256"]),
    }
    summary: dict[str, Any] = {
        "phase": 1,
        "schema_version": config.schema_version,
        "seed": config.seed,
        "counts": {
            "train_manifest_records": len(train_rows),
            "unique_train_physical_observations": len({row["group_id"] for row in train_rows}),
            "test_manifest_records": len(test_rows),
            "unique_test_physical_observations": len({row["group_id"] for row in test_rows}),
            "combined_manifest_records": len(train_rows) + len(test_rows),
            "combined_physical_observations": len(physical_rows),
            "independent_train_annotation_sets": len({row["annotation_set_id"] for row in train_rows}),
            "source_instance_annotations": len(source_annotation_ids),
            "repeated_train_physical_observations": len(
                {row["group_id"] for row in train_rows if row["has_repeated_annotation_variants"]}
            ),
            "repeated_train_manifest_records": sum(
                bool(row["has_repeated_annotation_variants"]) for row in train_rows
            ),
            "total_source_polygons": sum(int(row["total_polygon_count"]) for row in train_rows),
            "total_polygon_vertices": sum(
                int(row["total_polygon_vertex_count"]) for row in train_rows
            ),
            "total_stored_annotation_area": total_stored_area,
            "temporal_clusters": len(temporal_cluster_sizes),
            "singleton_temporal_clusters": sum(
                size == 1 for size in temporal_cluster_sizes.values()
            ),
            "two_member_temporal_clusters": sum(
                size == 2 for size in temporal_cluster_sizes.values()
            ),
            "cross_train_test_temporal_pairs": config.expected_cross_temporal_pairs,
            "train_physical_observations_connected_to_test": len(
                {row["group_id"] for row in train_rows if row["is_temporally_connected_to_test"]}
            ),
            "test_physical_observations_connected_to_train": sum(
                bool(row["is_temporally_connected_to_test"]) for row in test_rows
            ),
            "variant_count_row_distribution": {
                str(key): value for key, value in sorted(variant_count_distribution.items())
            },
            "populated_category_row_distribution": {
                str(key): value
                for key, value in sorted(populated_category_distribution.items())
            },
        },
        "categories": {
            "names": category_names,
            "source_instance_counts": category_totals,
        },
        "identifiers": {
            "record_id": "train:<source_coco_image_id> or official_test:<normalized_stem>",
            "physical_image_id": "physical:<normalized_stem>",
            "group_id": "NFC-normalized and case-folded physical filename stem",
            "annotation_set_id": "annotation_set:<source_coco_image_id>",
            "annotation_batch_id": "six-digit prefix only when supported by the COCO image ID",
        },
        "row_order": "train by group/batch/source ID, followed by test by group/record ID",
        "split_policy": {
            "train": config.train_split_value,
            "test": config.test_split_value,
            "phase2_resolution_required": True,
            "near-test_observations_removed_or_quarantined": False,
        },
        "test_restrictions": {
            "metadata_only": True,
            "forbidden_content_fields_are_null": True,
            "forbidden_fields": list(TEST_FORBIDDEN_CONTENT_FIELDS),
        },
        "temporal_metadata": {
            "window_seconds": config.temporal_window_seconds,
            "cluster_source": _project_relative(config.image_checksums_path, config.project_root),
            "mapping_sha256": config.expected_temporal_mapping_sha256,
            "cross_cluster_ids": list(config.expected_cross_temporal_cluster_ids),
            "known_cross_pairs": [
                {
                    "train_filename": pair.train_filename,
                    "test_filename": pair.test_filename,
                    "delta_seconds": pair.delta_seconds,
                }
                for pair in config.known_cross_temporal_pairs
            ],
        },
        "identical_hashes_under_different_filenames": duplicate_hashes_different_filenames,
        "validation": {
            "source_records_preserved": True,
            "annotation_variants_preserved": True,
            "group_metadata_consistent": True,
            "train_test_filename_non_overlap": True,
            "train_test_hash_non_overlap": True,
            "train_test_timestamp_non_overlap": True,
            "temporal_pairs_preserved": True,
            "csv_parquet_schema_and_row_parity": True,
            "deterministic_twin_build_verified": config.verify_reproducible_build,
            "raw_snapshot_matches_phase0": True,
            "test_content_restrictions_passed": True,
            "no_train_validation_split_assigned": True,
        },
        "input_sha256": dict(sorted(input_sha256.items())),
        "raw": {
            "snapshot_sha256": raw_digest,
            "unchanged": True,
        },
        "phase_gate": {
            "canonical_manifest_passed": True,
            "phase2_started": False,
        },
    }
    schema_document = manifest_schema_document(config)

    config.canonical_dir.parent.mkdir(parents=True, exist_ok=True)
    config.canonical_dir.mkdir(parents=True, exist_ok=True)
    if _is_relative_to(config.canonical_dir, config.raw_root):
        raise ManifestValidationError("Refusing to stage outputs under the raw root")

    with tempfile.TemporaryDirectory(
        prefix=".phase1-canonical-a-", dir=config.canonical_dir.parent
    ) as first_temp:
        first_dir = Path(first_temp)
        first_hashes = _write_artifact_set(
            first_dir,
            config,
            train_rows,
            test_rows,
            schema_document,
            summary,
            input_sha256,
        )
        if config.verify_reproducible_build:
            with tempfile.TemporaryDirectory(
                prefix=".phase1-canonical-b-", dir=config.canonical_dir.parent
            ) as second_temp:
                second_hashes = _write_artifact_set(
                    Path(second_temp),
                    config,
                    train_rows,
                    test_rows,
                    schema_document,
                    summary,
                    input_sha256,
                )
                if first_hashes != second_hashes:
                    raise ManifestValidationError(
                        "Two builds from identical inputs produced different artifacts"
                    )

        raw_after = snapshot_tree(config.raw_root)
        if raw_after != raw_before:
            raise ManifestValidationError("A raw file changed during the Phase 1 build")
        if not _evidence_hashes_unchanged(config, evidence.input_sha256):
            raise ManifestValidationError("Phase 0 evidence changed during the Phase 1 build")
        generated_files = _publish_artifacts(first_dir, config)

    LOGGER.info(
        "Phase 1 manifest passed: %d train records, %d test records, %d train groups",
        len(train_rows),
        len(test_rows),
        len({row["group_id"] for row in train_rows}),
    )
    return ManifestBuildResult(
        summary=summary,
        generated_files=generated_files,
        output_sha256=first_hashes,
        raw_unchanged=True,
    )


__all__ = [
    "FIELD_SPECS",
    "MANIFEST_COLUMNS",
    "TEST_FORBIDDEN_CONTENT_FIELDS",
    "FieldSpec",
    "KnownTemporalPair",
    "ManifestBuildResult",
    "ManifestConfig",
    "ManifestValidationError",
    "build_canonical_manifest",
    "extract_annotation_batch_id",
    "extract_source_site_suffix",
    "load_manifest_config",
    "manifest_schema_document",
    "normalize_filename",
    "parse_capture_timestamp",
    "sha256_file",
    "snapshot_digest",
    "snapshot_tree",
    "stable_annotation_set_id",
    "stable_group_id",
    "stable_physical_image_id",
    "stable_record_id",
    "validate_manifest_rows",
]
