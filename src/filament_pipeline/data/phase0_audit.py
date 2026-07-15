"""Leakage-safe, read-only Phase 0 audit for the MAGFiLO dataset.

The raw dataset is opened only for reading.  All generated evidence is written
under the configured reports directory, which is required to be outside the
raw root.  Annotation variants are compared but never combined into a new
training target.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import statistics
import tomllib
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

LOGGER = logging.getLogger("filament_pipeline.phase0")


@dataclass(frozen=True)
class AuditConfig:
    """Resolved configuration for a Phase 0 audit."""

    config_path: Path
    project_root: Path
    raw_root: Path
    train_images_dir: Path
    test_images_dir: Path
    annotation_path: Path
    reports_dir: Path
    evidence_dir: Path
    representative_dir: Path
    dataset_audit_report: Path
    dataset_schema_report: Path
    leakage_audit_report: Path
    seed: int = 2026
    representative_count: int = 24
    temporal_window_seconds: int = 60
    expected_width: int = 2048
    expected_height: int = 2048
    resize_audit_size: int = 1024
    bbox_tolerance: float = 1.0e-3
    area_relative_tolerance: float = 0.01
    verify_test_decode: bool = True
    allow_test_visual_analysis: bool = False
    hash_algorithm: str = "sha256"
    allowed_image_extensions: tuple[str, ...] = (".jpg", ".jpeg")
    expected_mode: str = "L"
    verify_polygon_topology: bool = True
    verify_area_consistency: bool = True
    verify_tight_bounding_boxes: bool = True
    preserve_annotation_variants: bool = True


@dataclass(frozen=True)
class PolygonCheck:
    """Geometry facts for one COCO polygon coordinate sequence."""

    finite: bool
    even_coordinate_count: bool
    distinct_vertices: int
    explicitly_closed: bool
    in_bounds: bool
    valid: bool
    validity_reason: str
    area: float | None
    bounds: tuple[float, float, float, float] | None
    issue_codes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class AuditResult:
    """Programmatic result returned by :func:`run_audit`."""

    summary: Mapping[str, Any]
    generated_files: tuple[Path, ...]
    fatal_count: int

    @property
    def passed_integrity_gate(self) -> bool:
        """Whether the dataset portion of the Phase 0 gate passed."""

        return self.fatal_count == 0


def _first(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return default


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


def load_config(path: str | Path) -> AuditConfig:
    """Load and resolve ``phase0.toml`` without mutating the filesystem.

    Paths in ``[project]`` and ``[outputs]`` are interpreted relative to
    ``project_root``.  ``project_root`` itself is interpreted relative to the
    configuration file.  Several descriptive aliases are accepted so that the
    interface remains readable while the canonical defaults stay minimal.
    """

    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        payload = tomllib.load(handle)

    project = payload.get("project", {})
    audit = payload.get("audit", {})
    outputs = payload.get("outputs", {})
    if not isinstance(project, Mapping) or not isinstance(audit, Mapping):
        raise ValueError("[project] and [audit] must be TOML tables")
    if not isinstance(outputs, Mapping):
        raise ValueError("[outputs] must be a TOML table")

    root_value = _first(project, "project_root", "root", default="..")
    project_root = _resolve(config_path.parent, root_value)
    raw_value = _first(
        project,
        "raw_root",
        "raw_dataset_root",
        "dataset_root",
        default="MAGFiLO_1.0_Kaggle_2026",
    )
    raw_root = _resolve(project_root, raw_value)

    train_value = _first(
        project,
        "train_images",
        "train_images_dir",
        default=str(Path(raw_value) / "train" / "train_images"),
    )
    test_value = _first(
        project,
        "test_images",
        "test_images_dir",
        default=str(Path(raw_value) / "test" / "test_images"),
    )
    annotation_value = _first(
        project,
        "annotation_json",
        "annotations",
        "annotation_path",
        default=str(
            Path(raw_value)
            / "train"
            / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
        ),
    )
    reports_value = _first(outputs, "reports_dir", "reports_root", default="reports")
    evidence_value = _first(
        outputs,
        "data_audit_dir",
        "evidence_dir",
        default=str(Path(reports_value) / "data_audit"),
    )
    representatives_value = _first(
        outputs,
        "representative_dir",
        default=str(Path(evidence_value) / "representative"),
    )
    dataset_audit_report_value = _first(
        outputs,
        "dataset_audit_report",
        default=str(Path(reports_value) / "DATASET_AUDIT.md"),
    )
    dataset_schema_report_value = _first(
        outputs,
        "dataset_schema_report",
        default=str(Path(reports_value) / "DATASET_SCHEMA.md"),
    )
    leakage_audit_report_value = _first(
        outputs,
        "leakage_audit_report",
        default=str(Path(reports_value) / "LEAKAGE_AUDIT.md"),
    )
    raw_extensions = _first(
        audit, "allowed_image_extensions", default=[".jpg", ".jpeg"]
    )
    if not isinstance(raw_extensions, list) or not all(
        isinstance(extension, str) for extension in raw_extensions
    ):
        raise ValueError("audit.allowed_image_extensions must be a list of strings")
    allowed_image_extensions = tuple(
        sorted(
            {
                extension.lower() if extension.startswith(".") else f".{extension.lower()}"
                for extension in raw_extensions
                if extension
            }
        )
    )

    config = AuditConfig(
        config_path=config_path,
        project_root=project_root,
        raw_root=raw_root,
        train_images_dir=_resolve(project_root, train_value),
        test_images_dir=_resolve(project_root, test_value),
        annotation_path=_resolve(project_root, annotation_value),
        reports_dir=_resolve(project_root, reports_value),
        evidence_dir=_resolve(project_root, evidence_value),
        representative_dir=_resolve(project_root, representatives_value),
        dataset_audit_report=_resolve(project_root, dataset_audit_report_value),
        dataset_schema_report=_resolve(project_root, dataset_schema_report_value),
        leakage_audit_report=_resolve(project_root, leakage_audit_report_value),
        seed=int(_first(audit, "seed", default=_first(project, "seed", default=2026))),
        representative_count=int(
            _first(audit, "representative_count", "representatives", default=24)
        ),
        temporal_window_seconds=int(
            _first(audit, "temporal_window_seconds", "temporal_threshold_seconds", default=60)
        ),
        expected_width=int(_first(audit, "expected_width", default=2048)),
        expected_height=int(_first(audit, "expected_height", default=2048)),
        resize_audit_size=int(
            _first(audit, "resize_audit_size", "resize_size", default=1024)
        ),
        bbox_tolerance=float(_first(audit, "bbox_tolerance", default=1.0e-3)),
        area_relative_tolerance=float(
            _first(audit, "area_relative_tolerance", default=0.01)
        ),
        verify_test_decode=bool(_first(audit, "verify_test_decode", default=True)),
        allow_test_visual_analysis=bool(
            _first(audit, "allow_test_visual_analysis", default=False)
        ),
        hash_algorithm=str(_first(audit, "hash_algorithm", default="sha256")).lower(),
        allowed_image_extensions=allowed_image_extensions,
        expected_mode=str(_first(audit, "expected_mode", default="L")),
        verify_polygon_topology=bool(
            _first(audit, "verify_polygon_topology", default=True)
        ),
        verify_area_consistency=bool(
            _first(audit, "verify_area_consistency", default=True)
        ),
        verify_tight_bounding_boxes=bool(
            _first(audit, "verify_tight_bounding_boxes", default=True)
        ),
        preserve_annotation_variants=bool(
            _first(audit, "preserve_annotation_variants", default=True)
        ),
    )
    _validate_config(config)
    return config


def _validate_config(config: AuditConfig) -> None:
    required = {
        "raw_root": config.raw_root,
        "train_images_dir": config.train_images_dir,
        "test_images_dir": config.test_images_dir,
        "annotation_path": config.annotation_path,
    }
    missing = [f"{name}={path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing configured input(s): " + ", ".join(missing))
    for label, path in {
        "reports_dir": config.reports_dir,
        "evidence_dir": config.evidence_dir,
        "representative_dir": config.representative_dir,
        "dataset_audit_report": config.dataset_audit_report,
        "dataset_schema_report": config.dataset_schema_report,
        "leakage_audit_report": config.leakage_audit_report,
    }.items():
        if _is_relative_to(path, config.raw_root):
            raise ValueError(f"{label} must not be inside the immutable raw root: {path}")
    if config.representative_count < 0:
        raise ValueError("representative_count must be nonnegative")
    if config.temporal_window_seconds < 0:
        raise ValueError("temporal_window_seconds must be nonnegative")
    if min(config.expected_width, config.expected_height, config.resize_audit_size) <= 0:
        raise ValueError("image dimensions and resize_audit_size must be positive")
    if not config.verify_test_decode:
        raise ValueError("Phase 0 requires verify_test_decode=true")
    if config.allow_test_visual_analysis:
        raise ValueError("Phase 0 requires allow_test_visual_analysis=false")
    if config.hash_algorithm != "sha256":
        raise ValueError("Phase 0 requires hash_algorithm='sha256'")
    if not config.allowed_image_extensions:
        raise ValueError("allowed_image_extensions must contain at least one suffix")
    if not config.expected_mode:
        raise ValueError("expected_mode must not be empty")
    required_safeguards = {
        "verify_polygon_topology": config.verify_polygon_topology,
        "verify_area_consistency": config.verify_area_consistency,
        "verify_tight_bounding_boxes": config.verify_tight_bounding_boxes,
        "preserve_annotation_variants": config.preserve_annotation_variants,
    }
    disabled = [name for name, enabled in required_safeguards.items() if not enabled]
    if disabled:
        raise ValueError("Phase 0 requires safeguard(s) enabled: " + ", ".join(disabled))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest for a file using bounded memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_tree(root: Path) -> dict[str, dict[str, Any]]:
    """Build a content snapshot of every regular file below ``root``."""

    snapshot: dict[str, dict[str, Any]] = {}
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = path.relative_to(root).as_posix()
        snapshot[relative] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return snapshot


def parse_capture_time(file_name: str) -> datetime | None:
    """Parse the leading fourteen-digit GONG timestamp from a filename."""

    prefix = Path(file_name).stem[:14]
    if len(prefix) != 14 or not prefix.isdigit():
        return None
    try:
        return datetime.strptime(prefix, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def normalize_group_id(file_name: str) -> str:
    """Return a stable observation identifier derived from the filename stem."""

    return unicodedata.normalize("NFC", Path(file_name).stem).casefold()


def build_observation_groups(
    image_records: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group independent COCO records that describe one physical JPEG."""

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in image_records:
        file_name = str(record.get("file_name", ""))
        groups[normalize_group_id(file_name)].append(dict(record))
    return {
        group_id: sorted(records, key=lambda item: str(item.get("id", "")))
        for group_id, records in sorted(groups.items())
    }


def find_temporal_pairs(
    observations: Sequence[Mapping[str, Any]], threshold_seconds: int = 60
) -> list[dict[str, Any]]:
    """Find unique physical observations captured within an inclusive window.

    Each input mapping needs ``file_name`` and ``split``.  An optional
    ``capture_time`` may be a :class:`datetime` or an ISO string; otherwise the
    filename timestamp is used.  Pairs are metadata-only, including for test.
    """

    timed: list[tuple[datetime, Mapping[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for item in observations:
        file_name = str(item["file_name"])
        split = str(item["split"])
        identity = (split, file_name)
        if identity in seen:
            continue
        seen.add(identity)
        value = item.get("capture_time")
        if isinstance(value, datetime):
            captured = value
        elif isinstance(value, str) and value:
            try:
                captured = datetime.fromisoformat(value)
            except ValueError:
                captured = parse_capture_time(file_name)
        else:
            captured = parse_capture_time(file_name)
        if captured is not None:
            timed.append((captured, item))
    timed.sort(key=lambda pair: (pair[0], str(pair[1]["split"]), str(pair[1]["file_name"])))

    pairs: list[dict[str, Any]] = []
    for left_index, (left_time, left) in enumerate(timed):
        for right_time, right in timed[left_index + 1 :]:
            delta = int((right_time - left_time).total_seconds())
            if delta > threshold_seconds:
                break
            split_left = str(left["split"])
            split_right = str(right["split"])
            split_set = {split_left, split_right}
            if split_set == {"train"}:
                relation = "within_train"
            elif split_set == {"test"}:
                relation = "within_test"
            else:
                relation = "cross_train_test"
            pair_left, pair_right = left, right
            pair_left_time, pair_right_time = left_time, right_time
            pair_split_left, pair_split_right = split_left, split_right
            # Keep cross-split evidence easy to consume: train is always A and
            # test is always B, independent of which capture occurred first.
            if relation == "cross_train_test" and split_left == "test":
                pair_left, pair_right = right, left
                pair_left_time, pair_right_time = right_time, left_time
                pair_split_left, pair_split_right = split_right, split_left
            pairs.append(
                {
                    "relation": relation,
                    "split_a": pair_split_left,
                    "file_name_a": str(pair_left["file_name"]),
                    "capture_time_a": pair_left_time.isoformat(sep=" "),
                    "split_b": pair_split_right,
                    "file_name_b": str(pair_right["file_name"]),
                    "capture_time_b": pair_right_time.isoformat(sep=" "),
                    "delta_seconds": delta,
                }
            )
    return pairs


def validate_polygon(
    coordinates: Sequence[Any], width: int, height: int, tolerance: float = 1.0e-6
) -> PolygonCheck:
    """Validate one flat COCO polygon without repairing it.

    Shapely is imported lazily so configuration and grouping helpers remain
    importable before optional audit dependencies are installed.
    """

    issue_codes: list[str] = []
    even = len(coordinates) % 2 == 0
    if not even:
        issue_codes.append("odd_coordinate_count")
    numeric: list[float] = []
    try:
        numeric = [float(value) for value in coordinates]
    except (TypeError, ValueError):
        issue_codes.append("nonnumeric_coordinate")
    finite = bool(numeric) and all(math.isfinite(value) for value in numeric)
    if numeric and not finite:
        issue_codes.append("nonfinite_coordinate")
    if not numeric:
        issue_codes.append("empty_polygon")
    usable = even and finite and len(numeric) >= 6
    if even and finite and len(numeric) < 6:
        issue_codes.append("fewer_than_three_vertices")
    points = list(zip(numeric[0::2], numeric[1::2])) if usable else []
    distinct = len(set(points))
    if usable and distinct < 3:
        issue_codes.append("fewer_than_three_distinct_vertices")
    explicitly_closed = bool(
        points
        and abs(points[0][0] - points[-1][0]) <= tolerance
        and abs(points[0][1] - points[-1][1]) <= tolerance
    )
    # COCO polygon rings are implicitly closed; repeating the first vertex is
    # optional.  Preserve this fact for the schema audit without misclassifying
    # a legal open coordinate sequence as an annotation defect.
    in_bounds = bool(points) and all(
        -tolerance <= x <= width + tolerance and -tolerance <= y <= height + tolerance
        for x, y in points
    )
    if usable and not in_bounds:
        issue_codes.append("coordinate_out_of_bounds")

    valid = False
    reason = "geometry not constructed"
    area: float | None = None
    bounds: tuple[float, float, float, float] | None = None
    if usable and distinct >= 3:
        from shapely.geometry import Polygon
        from shapely.validation import explain_validity

        geometry = Polygon(points)
        valid = bool(geometry.is_valid and not geometry.is_empty and geometry.area > 0)
        reason = "Valid Geometry" if valid else explain_validity(geometry)
        area = float(geometry.area)
        bounds = tuple(float(value) for value in geometry.bounds)
        if geometry.is_empty or geometry.area <= 0:
            issue_codes.append("nonpositive_polygon_area")
        if not geometry.is_valid:
            issue_codes.append("invalid_polygon_topology")
    return PolygonCheck(
        finite=finite,
        even_coordinate_count=even,
        distinct_vertices=distinct,
        explicitly_closed=explicitly_closed,
        in_bounds=in_bounds,
        valid=valid,
        validity_reason=reason,
        area=area,
        bounds=bounds,
        issue_codes=tuple(issue_codes),
    )


def _discover_images(directory: Path, allowed_extensions: Sequence[str]) -> list[Path]:
    allowed = set(allowed_extensions)
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
    )


def _inspect_images(
    config: AuditConfig, raw_snapshot: Mapping[str, Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from PIL import Image

    rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for split, directory in (("train", config.train_images_dir), ("test", config.test_images_dir)):
        for path in _discover_images(directory, config.allowed_image_extensions):
            relative_raw = path.relative_to(config.raw_root).as_posix()
            row: dict[str, Any] = {
                "split": split,
                "file_name": path.name,
                "relative_path": relative_raw,
                "size_bytes": path.stat().st_size,
                "sha256": raw_snapshot[relative_raw]["sha256"],
                "capture_time": "",
                "decode_ok": False,
                "width": "",
                "height": "",
                "mode": "",
                "format": "",
                "error": "",
            }
            captured = parse_capture_time(path.name)
            row["capture_time"] = captured.isoformat(sep=" ") if captured else ""
            if captured is None:
                issues.append(_issue("warning", "filename_timestamp_unparseable", file_name=path.name))
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    row.update(
                        {
                            "decode_ok": True,
                            "width": image.width,
                            "height": image.height,
                            "mode": image.mode,
                            "format": image.format or "",
                        }
                    )
                if (row["width"], row["height"]) != (
                    config.expected_width,
                    config.expected_height,
                ):
                    issues.append(
                        _issue(
                            "fatal",
                            "unexpected_image_dimensions",
                            file_name=path.name,
                            detail=f"observed={row['width']}x{row['height']}",
                        )
                    )
                if row["mode"] != config.expected_mode:
                    issues.append(
                        _issue(
                            "warning",
                            "unexpected_image_mode",
                            file_name=path.name,
                            detail=f"observed={row['mode']}; expected={config.expected_mode}",
                        )
                    )
            except Exception as exc:  # Pillow raises several format-specific exceptions.
                row["error"] = f"{type(exc).__name__}: {exc}"
                issues.append(
                    _issue(
                        "fatal",
                        "image_decode_failed",
                        file_name=path.name,
                        detail=row["error"],
                    )
                )
            rows.append(row)
    return rows, issues


def _issue(
    severity: str,
    issue_code: str,
    *,
    image_id: str = "",
    annotation_id: str = "",
    group_id: str = "",
    file_name: str = "",
    detail: str = "",
) -> dict[str, Any]:
    return {
        "severity": severity,
        "issue_code": issue_code,
        "image_id": image_id,
        "annotation_id": annotation_id,
        "group_id": group_id,
        "file_name": file_name,
        "detail": detail,
    }


def _annotation_batch_id(record_id: Any) -> str:
    value = str(record_id)
    return value.split("-", 1)[0] if "-" in value else ""


def _validate_coco(
    coco: Mapping[str, Any],
    config: AuditConfig,
    image_rows: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[int, str],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    image_records = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])
    issues: list[dict[str, Any]] = []
    if not isinstance(image_records, list) or not isinstance(annotations, list):
        raise ValueError("COCO images and annotations must be lists")
    if not isinstance(categories, list):
        raise ValueError("COCO categories must be a list")

    category_names: dict[int, str] = {}
    for category in categories:
        category_id = int(category["id"])
        if category_id in category_names:
            issues.append(_issue("fatal", "duplicate_category_id", detail=str(category_id)))
        category_names[category_id] = str(category.get("name", ""))

    records_by_id: dict[str, dict[str, Any]] = {}
    for raw_record in image_records:
        record = dict(raw_record)
        record_id = str(record.get("id", ""))
        if not record_id:
            issues.append(_issue("fatal", "missing_image_record_id"))
        elif record_id in records_by_id:
            issues.append(_issue("fatal", "duplicate_image_record_id", image_id=record_id))
        records_by_id[record_id] = record

    annotations_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    annotation_ids: set[str] = set()
    for raw_annotation in annotations:
        annotation = dict(raw_annotation)
        annotation_id = str(annotation.get("id", ""))
        image_id = str(annotation.get("image_id", ""))
        if not annotation_id:
            issues.append(_issue("fatal", "missing_annotation_id", image_id=image_id))
        elif annotation_id in annotation_ids:
            issues.append(
                _issue(
                    "fatal", "duplicate_annotation_id", image_id=image_id, annotation_id=annotation_id
                )
            )
        annotation_ids.add(annotation_id)
        if image_id not in records_by_id:
            issues.append(
                _issue(
                    "fatal",
                    "annotation_references_missing_image_record",
                    image_id=image_id,
                    annotation_id=annotation_id,
                )
            )
            continue
        annotations_by_image[image_id].append(annotation)

    groups = build_observation_groups(image_records)
    train_by_name = {
        str(row["file_name"]): row for row in image_rows if str(row["split"]) == "train"
    }
    record_names = {str(record.get("file_name", "")) for record in image_records}
    for file_name in sorted(set(train_by_name) - record_names):
        issues.append(_issue("fatal", "train_image_without_coco_record", file_name=file_name))
    for file_name in sorted(record_names - set(train_by_name)):
        issues.append(_issue("fatal", "coco_record_without_train_image", file_name=file_name))

    group_summaries: dict[str, dict[str, Any]] = {}
    for group_id, records in groups.items():
        file_names = {str(record.get("file_name", "")) for record in records}
        urls = {str(record.get("url", "")) for record in records}
        captures = {str(record.get("date_captured", "")) for record in records}
        dimensions = {
            (int(record.get("width", -1)), int(record.get("height", -1))) for record in records
        }
        file_name = sorted(file_names)[0] if file_names else ""
        for field_name, values in (
            ("file_name", file_names),
            ("url", urls),
            ("date_captured", captures),
            ("dimensions", dimensions),
        ):
            if len(values) != 1:
                issues.append(
                    _issue(
                        "fatal",
                        "observation_group_metadata_disagreement",
                        group_id=group_id,
                        file_name=file_name,
                        detail=f"field={field_name}; values={sorted(str(value) for value in values)}",
                    )
                )
        row = train_by_name.get(file_name)
        if row is not None:
            for record in records:
                if (int(record.get("width", -1)), int(record.get("height", -1))) != (
                    int(row["width"]),
                    int(row["height"]),
                ):
                    issues.append(
                        _issue(
                            "fatal",
                            "coco_image_dimension_mismatch",
                            image_id=str(record.get("id", "")),
                            group_id=group_id,
                            file_name=file_name,
                        )
                    )

        record_ids = [str(record.get("id", "")) for record in records]
        instance_counts = [len(annotations_by_image.get(record_id, [])) for record_id in record_ids]
        histograms = []
        for record_id in record_ids:
            histogram = Counter(
                int(annotation.get("category_id", -1))
                for annotation in annotations_by_image.get(record_id, [])
            )
            histograms.append(dict(sorted(histogram.items())))
        group_summaries[group_id] = {
            "group_id": group_id,
            "file_name": file_name,
            "capture_time": sorted(captures)[0] if captures else "",
            "width": sorted(dimensions)[0][0] if dimensions else "",
            "height": sorted(dimensions)[0][1] if dimensions else "",
            "sha256": str(row["sha256"]) if row else "",
            "record_count": len(records),
            "record_ids": record_ids,
            "annotation_batch_ids": [_annotation_batch_id(record_id) for record_id in record_ids],
            "instance_counts": instance_counts,
            "category_histograms": histograms,
        }

    fatal_polygon_codes = {
        "odd_coordinate_count",
        "nonnumeric_coordinate",
        "nonfinite_coordinate",
        "empty_polygon",
        "fewer_than_three_vertices",
        "fewer_than_three_distinct_vertices",
        "coordinate_out_of_bounds",
        "nonpositive_polygon_area",
    }
    for image_id in sorted(annotations_by_image):
        record = records_by_id[image_id]
        width = int(record.get("width", 0))
        height = int(record.get("height", 0))
        file_name = str(record.get("file_name", ""))
        group_id = normalize_group_id(file_name)
        for annotation in sorted(annotations_by_image[image_id], key=lambda item: str(item.get("id"))):
            annotation_id = str(annotation.get("id", ""))
            category_id = int(annotation.get("category_id", -1))
            if category_id not in category_names:
                issues.append(
                    _issue(
                        "fatal",
                        "unknown_category_id",
                        image_id=image_id,
                        annotation_id=annotation_id,
                        group_id=group_id,
                        file_name=file_name,
                        detail=str(category_id),
                    )
                )
            stored_area = annotation.get("area")
            if not isinstance(stored_area, (int, float)) or not math.isfinite(float(stored_area)):
                issues.append(
                    _issue(
                        "fatal", "invalid_stored_area", image_id=image_id, annotation_id=annotation_id
                    )
                )
            elif float(stored_area) <= 0:
                issues.append(
                    _issue(
                        "fatal", "nonpositive_stored_area", image_id=image_id, annotation_id=annotation_id
                    )
                )
            bbox = annotation.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                issues.append(
                    _issue("fatal", "invalid_bbox", image_id=image_id, annotation_id=annotation_id)
                )
                bbox_values: list[float] = []
            else:
                try:
                    bbox_values = [float(value) for value in bbox]
                except (TypeError, ValueError):
                    bbox_values = []
                if (
                    len(bbox_values) != 4
                    or not all(math.isfinite(value) for value in bbox_values)
                    or bbox_values[2] <= 0
                    or bbox_values[3] <= 0
                ):
                    issues.append(
                        _issue(
                            "fatal", "invalid_bbox", image_id=image_id, annotation_id=annotation_id
                        )
                    )
            segmentation = annotation.get("segmentation")
            if not isinstance(segmentation, list) or not segmentation:
                issues.append(
                    _issue(
                        "fatal", "missing_polygon_segmentation", image_id=image_id, annotation_id=annotation_id
                    )
                )
                continue
            polygon_bounds: list[tuple[float, float, float, float]] = []
            for polygon_index, coordinates in enumerate(segmentation):
                if not isinstance(coordinates, list):
                    issues.append(
                        _issue(
                            "fatal",
                            "polygon_coordinates_not_list",
                            image_id=image_id,
                            annotation_id=annotation_id,
                            detail=f"polygon_index={polygon_index}",
                        )
                    )
                    continue
                check = validate_polygon(coordinates, width, height)
                if check.bounds is not None:
                    polygon_bounds.append(check.bounds)
                for code in check.issue_codes:
                    severity = "fatal" if code in fatal_polygon_codes else "warning"
                    issues.append(
                        _issue(
                            severity,
                            code,
                            image_id=image_id,
                            annotation_id=annotation_id,
                            group_id=group_id,
                            file_name=file_name,
                            detail=(
                                f"polygon_index={polygon_index}; {check.validity_reason}"
                                if code == "invalid_polygon_topology"
                                else f"polygon_index={polygon_index}"
                            ),
                        )
                    )
            if bbox_values and polygon_bounds:
                min_x = min(bounds[0] for bounds in polygon_bounds)
                min_y = min(bounds[1] for bounds in polygon_bounds)
                max_x = max(bounds[2] for bounds in polygon_bounds)
                max_y = max(bounds[3] for bounds in polygon_bounds)
                tight = [min_x, min_y, max_x - min_x, max_y - min_y]
                bx, by, bw, bh = bbox_values
                tolerance = config.bbox_tolerance
                contains = (
                    bx <= min_x + tolerance
                    and by <= min_y + tolerance
                    and bx + bw >= max_x - tolerance
                    and by + bh >= max_y - tolerance
                )
                if not contains:
                    issues.append(
                        _issue(
                            "fatal",
                            "bbox_does_not_contain_polygon",
                            image_id=image_id,
                            annotation_id=annotation_id,
                            group_id=group_id,
                            file_name=file_name,
                            detail=f"bbox={bbox_values}; polygon_bounds={[min_x, min_y, max_x, max_y]}",
                        )
                    )
                max_delta = max(abs(observed - expected) for observed, expected in zip(bbox_values, tight))
                if max_delta > tolerance:
                    issues.append(
                        _issue(
                            "warning",
                            "bbox_not_tight",
                            image_id=image_id,
                            annotation_id=annotation_id,
                            group_id=group_id,
                            file_name=file_name,
                            detail=f"max_delta={max_delta:.6f}; bbox={bbox_values}; tight={tight}",
                        )
                    )
    return groups, dict(annotations_by_image), category_names, issues, group_summaries


def _rasterize_annotations(
    annotations: Sequence[Mapping[str, Any]], width: int, height: int
) -> Any:
    import numpy as np
    from pycocotools import mask as mask_utils

    mask = np.zeros((height, width), dtype=np.uint8)
    for annotation in annotations:
        segmentation = annotation.get("segmentation")
        if not isinstance(segmentation, list) or not segmentation:
            continue
        rles = mask_utils.frPyObjects(segmentation, height, width)
        rle = mask_utils.merge(rles) if isinstance(rles, list) else rles
        decoded = mask_utils.decode(rle)
        if decoded.ndim == 3:
            decoded = decoded.max(axis=2)
        mask |= decoded.astype(np.uint8)
    return mask


def _raster_annotation_area(
    annotation: Mapping[str, Any], width: int, height: int
) -> float:
    from pycocotools import mask as mask_utils

    rles = mask_utils.frPyObjects(annotation["segmentation"], height, width)
    rle = mask_utils.merge(rles) if isinstance(rles, list) else rles
    return float(mask_utils.area(rle))


def _add_raster_area_issues(
    annotations_by_image: Mapping[str, Sequence[Mapping[str, Any]]],
    records_by_id: Mapping[str, Mapping[str, Any]],
    tolerance: float,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for image_id in sorted(annotations_by_image):
        record = records_by_id[image_id]
        width, height = int(record["width"]), int(record["height"])
        for annotation in annotations_by_image[image_id]:
            annotation_id = str(annotation.get("id", ""))
            try:
                raster_area = _raster_annotation_area(annotation, width, height)
            except Exception as exc:
                issues.append(
                    _issue(
                        "fatal",
                        "polygon_rasterization_failed",
                        image_id=image_id,
                        annotation_id=annotation_id,
                        file_name=str(record.get("file_name", "")),
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            stored = float(annotation.get("area", math.nan))
            allowed = max(1.0, tolerance * max(raster_area, stored, 1.0))
            if not math.isfinite(stored) or abs(raster_area - stored) > allowed:
                issues.append(
                    _issue(
                        "warning",
                        "stored_area_raster_mismatch",
                        image_id=image_id,
                        annotation_id=annotation_id,
                        file_name=str(record.get("file_name", "")),
                        detail=f"stored={stored}; raster={raster_area}; tolerance={allowed}",
                    )
                )
    return issues


def _compute_agreement(
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    annotations_by_image: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    import numpy as np

    rows: list[dict[str, Any]] = []
    for group_id, records in groups.items():
        if len(records) < 2:
            continue
        masks: dict[str, Any] = {}
        histograms: dict[str, Counter[int]] = {}
        for record in records:
            record_id = str(record["id"])
            annotations = annotations_by_image.get(record_id, [])
            masks[record_id] = _rasterize_annotations(
                annotations, int(record["width"]), int(record["height"])
            )
            histograms[record_id] = Counter(int(item["category_id"]) for item in annotations)
        for left, right in combinations(records, 2):
            left_id, right_id = str(left["id"]), str(right["id"])
            left_mask, right_mask = masks[left_id], masks[right_id]
            intersection = int(np.logical_and(left_mask, right_mask).sum())
            left_area, right_area = int(left_mask.sum()), int(right_mask.sum())
            union = left_area + right_area - intersection
            iou = 1.0 if union == 0 else intersection / union
            denominator = left_area + right_area
            dice = 1.0 if denominator == 0 else 2 * intersection / denominator
            left_annotations = annotations_by_image.get(left_id, [])
            right_annotations = annotations_by_image.get(right_id, [])
            rows.append(
                {
                    "group_id": group_id,
                    "file_name": str(left["file_name"]),
                    "record_id_a": left_id,
                    "record_id_b": right_id,
                    "annotation_batch_a": _annotation_batch_id(left_id),
                    "annotation_batch_b": _annotation_batch_id(right_id),
                    "instance_count_a": len(left_annotations),
                    "instance_count_b": len(right_annotations),
                    "instance_count_agrees": len(left_annotations) == len(right_annotations),
                    "category_histogram_a": json.dumps(
                        dict(sorted(histograms[left_id].items())), sort_keys=True
                    ),
                    "category_histogram_b": json.dumps(
                        dict(sorted(histograms[right_id].items())), sort_keys=True
                    ),
                    "category_histogram_agrees": histograms[left_id] == histograms[right_id],
                    "foreground_pixels_a": left_area,
                    "foreground_pixels_b": right_area,
                    "intersection_pixels": intersection,
                    "union_pixels": union,
                    "binary_iou": round(iou, 10),
                    "binary_dice": round(dice, 10),
                }
            )
    return rows


def _resize_fidelity(
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    annotations_by_image: Mapping[str, Sequence[Mapping[str, Any]]],
    target_size: int,
) -> list[dict[str, Any]]:
    import numpy as np
    from PIL import Image

    rows: list[dict[str, Any]] = []
    resampling = Image.Resampling.NEAREST
    for group_id, records in groups.items():
        for record in records:
            record_id = str(record["id"])
            width, height = int(record["width"]), int(record["height"])
            original = _rasterize_annotations(
                annotations_by_image.get(record_id, []), width, height
            ).astype(bool)
            image = Image.fromarray(original.astype(np.uint8) * 255, mode="L")
            reduced = image.resize((target_size, target_size), resample=resampling)
            restored = np.asarray(
                reduced.resize((width, height), resample=resampling), dtype=np.uint8
            ) > 0
            original_pixels = int(original.sum())
            restored_pixels = int(restored.sum())
            intersection = int(np.logical_and(original, restored).sum())
            union = int(np.logical_or(original, restored).sum())
            lost = int(np.logical_and(original, ~restored).sum())
            gained = int(np.logical_and(~original, restored).sum())
            rows.append(
                {
                    "group_id": group_id,
                    "file_name": str(record["file_name"]),
                    "record_id": record_id,
                    "source_width": width,
                    "source_height": height,
                    "audit_width": target_size,
                    "audit_height": target_size,
                    "foreground_pixels_original": original_pixels,
                    "foreground_pixels_restored": restored_pixels,
                    "lost_foreground_pixels": lost,
                    "gained_foreground_pixels": gained,
                    "lost_fraction": round(lost / original_pixels, 10) if original_pixels else 0.0,
                    "binary_iou": round(intersection / union, 10) if union else 1.0,
                }
            )
    return rows


def _temporal_clusters(
    observations: Sequence[Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]]
) -> dict[tuple[str, str], str]:
    identities = sorted((str(row["split"]), str(row["file_name"])) for row in observations)
    parent = {identity: identity for identity in identities}

    def find(node: tuple[str, str]) -> tuple[str, str]:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: tuple[str, str], right: tuple[str, str]) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for pair in pairs:
        union(
            (str(pair["split_a"]), str(pair["file_name_a"])),
            (str(pair["split_b"]), str(pair["file_name_b"])),
        )
    roots = sorted({find(identity) for identity in identities})
    labels = {root: f"TC-{index:04d}" for index, root in enumerate(roots, start=1)}
    return {identity: labels[find(identity)] for identity in identities}


def _spine_length(spine: Any) -> tuple[float, float]:
    if not isinstance(spine, list) or len(spine) < 4 or len(spine) % 2:
        return 0.0, 1.0
    try:
        points = [(float(x), float(y)) for x, y in zip(spine[0::2], spine[1::2])]
    except (TypeError, ValueError):
        return 0.0, 1.0
    length = sum(math.dist(left, right) for left, right in zip(points, points[1:]))
    chord = math.dist(points[0], points[-1])
    tortuosity = length / chord if chord > 0 else 1.0
    return length, tortuosity


def _representative_metrics(
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    annotations_by_image: Mapping[str, Sequence[Mapping[str, Any]]],
    agreement_rows: Sequence[Mapping[str, Any]],
    config: AuditConfig,
) -> list[dict[str, Any]]:
    from PIL import Image, ImageStat

    disagreement = defaultdict(lambda: 1.0)
    for row in agreement_rows:
        group_id = str(row["group_id"])
        disagreement[group_id] = min(disagreement[group_id], float(row["binary_iou"]))

    metrics: list[dict[str, Any]] = []
    for group_id, records in groups.items():
        all_annotations = [
            item
            for record in records
            for item in annotations_by_image.get(str(record["id"]), [])
        ]
        areas = [float(item.get("area", 0.0)) for item in all_annotations]
        counts = [len(annotations_by_image.get(str(record["id"]), [])) for record in records]
        thin_widths: list[float] = []
        tortuosities: list[float] = []
        limb_scores: list[float] = []
        width, height = int(records[0]["width"]), int(records[0]["height"])
        for annotation in all_annotations:
            bbox = annotation.get("bbox", [0, 0, width, height])
            if isinstance(bbox, list) and len(bbox) == 4:
                bx, by, bw, bh = [float(value) for value in bbox]
                thin_widths.append(min(bw, bh))
                cx, cy = bx + bw / 2, by + bh / 2
                limb_scores.append(
                    math.hypot(cx - width / 2, cy - height / 2)
                    / math.hypot(width / 2, height / 2)
                )
            _, tortuosity = _spine_length(annotation.get("spine"))
            tortuosities.append(tortuosity)

        canonical = records[0]
        canonical_annotations = annotations_by_image.get(str(canonical["id"]), [])
        crop_std = math.inf
        if canonical_annotations:
            boxes = [item.get("bbox") for item in canonical_annotations]
            valid_boxes = [box for box in boxes if isinstance(box, list) and len(box) == 4]
            if valid_boxes:
                x0 = max(0, math.floor(min(float(box[0]) for box in valid_boxes) - 16))
                y0 = max(0, math.floor(min(float(box[1]) for box in valid_boxes) - 16))
                x1 = min(
                    width,
                    math.ceil(max(float(box[0]) + float(box[2]) for box in valid_boxes) + 16),
                )
                y1 = min(
                    height,
                    math.ceil(max(float(box[1]) + float(box[3]) for box in valid_boxes) + 16),
                )
                image_path = config.train_images_dir / str(canonical["file_name"])
                with Image.open(image_path) as image:
                    crop = image.convert("L").crop((x0, y0, x1, y1))
                    crop_std = float(ImageStat.Stat(crop).stddev[0])

        tie_break = hashlib.sha256(f"{config.seed}:{group_id}".encode()).hexdigest()
        metrics.append(
            {
                "group_id": group_id,
                "file_name": str(canonical["file_name"]),
                "min_area": min(areas, default=math.inf),
                "max_area": max(areas, default=0.0),
                "thin_width": min(thin_widths, default=math.inf),
                "tortuosity": max(tortuosities, default=1.0),
                "crowding": max(counts, default=0),
                "limb_score": max(limb_scores, default=0.0),
                "crop_std": crop_std,
                "min_pairwise_iou": disagreement[group_id],
                "tie_break": tie_break,
            }
        )
    return metrics


def _select_representatives(
    metrics: Sequence[Mapping[str, Any]], count: int
) -> list[dict[str, Any]]:
    criteria = [
        ("small", "min_area", False),
        ("large", "max_area", True),
        ("thin", "thin_width", False),
        ("complex_branched_proxy", "tortuosity", True),
        ("crowded", "crowding", True),
        ("limb_adjacent", "limb_score", True),
        ("low_contrast", "crop_std", False),
        ("high_disagreement", "min_pairwise_iou", False),
    ]
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    while len(selected) < min(count, len(metrics)):
        made_progress = False
        for label, key, descending in criteria:
            if len(selected) >= min(count, len(metrics)):
                break
            candidates = [row for row in metrics if str(row["group_id"]) not in selected_ids]
            if label == "high_disagreement":
                candidates = [row for row in candidates if float(row[key]) < 1.0]
            if not candidates:
                continue
            candidates.sort(
                key=lambda row: (
                    -float(row[key]) if descending else float(row[key]),
                    str(row["tie_break"]),
                    str(row["group_id"]),
                )
            )
            chosen = dict(candidates[0])
            chosen["selection_reason"] = label
            chosen["selection_score"] = chosen[key]
            selected.append(chosen)
            selected_ids.add(str(chosen["group_id"]))
            made_progress = True
        if not made_progress:
            break
    return selected


def _write_representative_overlays(
    selections: Sequence[Mapping[str, Any]],
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    annotations_by_image: Mapping[str, Sequence[Mapping[str, Any]]],
    config: AuditConfig,
) -> list[dict[str, Any]]:
    from PIL import Image, ImageDraw

    palette = [
        (255, 64, 64, 48),
        (64, 220, 96, 48),
        (64, 144, 255, 48),
        (255, 196, 64, 48),
    ]
    output_rows: list[dict[str, Any]] = []
    output_size = min(1024, config.expected_width, config.expected_height)
    config.representative_dir.mkdir(parents=True, exist_ok=True)
    for index, selection in enumerate(selections, start=1):
        group_id = str(selection["group_id"])
        records = groups[group_id]
        file_name = str(records[0]["file_name"])
        with Image.open(config.train_images_dir / file_name) as source:
            source = source.convert("L")
            scale_x, scale_y = output_size / source.width, output_size / source.height
            canvas = source.resize((output_size, output_size)).convert("RGBA")
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay, "RGBA")
        for variant_index, record in enumerate(records):
            color = palette[variant_index % len(palette)]
            outline = color[:3] + (230,)
            for annotation in annotations_by_image.get(str(record["id"]), []):
                segmentation = annotation.get("segmentation", [])
                if not isinstance(segmentation, list):
                    continue
                for coordinates in segmentation:
                    if not isinstance(coordinates, list) or len(coordinates) < 6:
                        continue
                    points = [
                        (float(x) * scale_x, float(y) * scale_y)
                        for x, y in zip(coordinates[0::2], coordinates[1::2])
                    ]
                    draw.polygon(points, fill=color, outline=outline, width=2)
        rendered = Image.alpha_composite(canvas, overlay).convert("RGB")
        safe_reason = str(selection["selection_reason"]).replace("/", "_")
        output_name = f"{index:02d}_{safe_reason}_{group_id}.png"
        output_path = config.representative_dir / output_name
        rendered.save(output_path, format="PNG", optimize=True)
        output_rows.append(
            {
                "rank": index,
                "selection_reason": selection["selection_reason"],
                "selection_score": selection["selection_score"],
                "group_id": group_id,
                "file_name": file_name,
                "record_ids": json.dumps([str(record["id"]) for record in records]),
                "overlay_path": output_path.relative_to(config.project_root).as_posix(),
            }
        )
    return output_rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "max": max(values),
    }


def _duplicate_hash_statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Summarize exact-content duplicate groups for image inventory rows."""

    counts = Counter(str(row["sha256"]) for row in rows if row.get("sha256"))
    duplicate_sizes = [count for count in counts.values() if count > 1]
    return {
        "duplicate_hash_groups": len(duplicate_sizes),
        "files_in_duplicate_hash_groups": sum(duplicate_sizes),
        "duplicate_excess_files": sum(count - 1 for count in duplicate_sizes),
    }


def _image_property_counts(
    rows: Sequence[Mapping[str, Any]], key: str
) -> dict[str, dict[str, int]]:
    """Count decoded-image metadata overall and by split."""

    result: dict[str, dict[str, int]] = {}
    for label, selected in (
        ("all", rows),
        ("train", [row for row in rows if row["split"] == "train"]),
        ("test", [row for row in rows if row["split"] == "test"]),
    ):
        result[label] = dict(
            sorted(
                Counter(
                    str(row[key])
                    for row in selected
                    if bool(row.get("decode_ok")) and row.get(key) != ""
                ).items()
            )
        )
    return result


def _markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")
    return "\n".join(lines)


def _write_reports(
    config: AuditConfig,
    summary: Mapping[str, Any],
    issues: Sequence[Mapping[str, Any]],
    temporal_pairs: Sequence[Mapping[str, Any]],
    category_names: Mapping[int, str],
    representative_rows: Sequence[Mapping[str, Any]],
) -> tuple[Path, Path, Path]:
    severity_counts = Counter(str(row["severity"]) for row in issues)
    code_counts = Counter(str(row["issue_code"]) for row in issues)
    dataset_audit = config.dataset_audit_report
    dataset_schema = config.dataset_schema_report
    leakage_audit = config.leakage_audit_report

    dataset_text = f"""# Phase 0 Dataset Audit

This report is generated by the read-only Phase 0 audit. No annotations were
repaired, merged, converted, or discarded.

## Inventory

{_markdown_table(
    ["Measure", "Value"],
    [
        ("Train JPEGs", summary['images']['train']),
        ("Test JPEGs", summary['images']['test']),
        ("COCO image records", summary['coco']['image_records']),
        ("Physical train observations", summary['coco']['observation_groups']),
        ("Repeated observations", summary['coco']['repeated_observation_groups']),
        ("Instance annotations", summary['coco']['annotations']),
        ("Raw bytes", summary['raw']['bytes']),
    ],
)}

## Integrity result

- Dataset integrity gate: **{'PASS' if summary['phase_gate']['dataset_integrity_passed'] else 'BLOCKED'}**
- Fatal issues: {severity_counts.get('fatal', 0)}
- Warnings: {severity_counts.get('warning', 0)}
- Raw snapshot unchanged: {summary['raw']['unchanged']}

## Image integrity metadata

{_markdown_table(
    ['Property', 'All', 'Train', 'Test'],
    [
        (
            'Format',
            json.dumps(summary['images']['format_counts']['all'], sort_keys=True),
            json.dumps(summary['images']['format_counts']['train'], sort_keys=True),
            json.dumps(summary['images']['format_counts']['test'], sort_keys=True),
        ),
        (
            'Mode',
            json.dumps(summary['images']['mode_counts']['all'], sort_keys=True),
            json.dumps(summary['images']['mode_counts']['train'], sort_keys=True),
            json.dumps(summary['images']['mode_counts']['test'], sort_keys=True),
        ),
        (
            'Dimensions',
            json.dumps(summary['images']['dimension_counts']['all'], sort_keys=True),
            json.dumps(summary['images']['dimension_counts']['train'], sort_keys=True),
            json.dumps(summary['images']['dimension_counts']['test'], sort_keys=True),
        ),
    ],
)}

- Corrupt or undecodable images: {summary['images']['corrupt_or_undecodable']}
- Train images without a COCO record: {summary['missing_references']['train_images_without_coco_record']}
- COCO filenames without a physical train image: {summary['missing_references']['coco_filenames_without_physical_train_image']}
- Annotations without an image record: {summary['missing_references']['annotations_without_image_record']}

## Exact duplicate hashes

{_markdown_table(
    ['Subset', 'Duplicate hash groups', 'Files in groups', 'Excess files'],
    [
        (
            subset,
            values['duplicate_hash_groups'],
            values['files_in_duplicate_hash_groups'],
            values['duplicate_excess_files'],
        )
        for subset, values in summary['images']['exact_duplicate_hashes'].items()
    ],
)}

## Record multiplicity and object counts

{_markdown_table(
    ['Annotation records per physical observation', 'Physical observations'],
    sorted(summary['coco']['annotation_record_multiplicity'].items(), key=lambda item: int(item[0])),
)}

- Empty COCO image records: {summary['coco']['empty_image_records']}
- Empty physical observations across all variants: {summary['coco']['empty_physical_observations']}

{_markdown_table(
    ['Distribution', 'Count', 'Min', 'Median', 'Mean', 'Max'],
    [
        (
            'Objects per COCO image record',
            summary['coco']['objects_per_image_record']['count'],
            summary['coco']['objects_per_image_record']['min'],
            summary['coco']['objects_per_image_record']['median'],
            summary['coco']['objects_per_image_record']['mean'],
            summary['coco']['objects_per_image_record']['max'],
        ),
        *[
            (
                label,
                summary['stored_instance_geometry'][key]['count'],
                summary['stored_instance_geometry'][key]['min'],
                summary['stored_instance_geometry'][key]['median'],
                summary['stored_instance_geometry'][key]['mean'],
                summary['stored_instance_geometry'][key]['max'],
            )
            for label, key in (
                ('Stored foreground area (px)', 'foreground_area_pixels'),
                ('BBox width (px)', 'bbox_width_pixels'),
                ('BBox height (px)', 'bbox_height_pixels'),
                ('BBox area (px)', 'bbox_area_pixels'),
            )
        ],
        (
            'Unioned foreground per record (px)',
            summary['per_record_foreground']['union_pixels']['count'],
            summary['per_record_foreground']['union_pixels']['min'],
            summary['per_record_foreground']['union_pixels']['median'],
            summary['per_record_foreground']['union_pixels']['mean'],
            summary['per_record_foreground']['union_pixels']['max'],
        ),
        (
            'Unioned foreground fraction per record',
            summary['per_record_foreground']['fraction_of_image']['count'],
            summary['per_record_foreground']['fraction_of_image']['min'],
            summary['per_record_foreground']['fraction_of_image']['median'],
            summary['per_record_foreground']['fraction_of_image']['mean'],
            summary['per_record_foreground']['fraction_of_image']['max'],
        ),
    ],
)}

## Annotation issue counts

{_markdown_table(['Issue', 'Count'], sorted(code_counts.items()))}

## Annotation variants

Pairwise binary mask agreement is diagnostic only. The source annotation sets
remain independent. Instance-count disagreements occur in
{summary['agreement']['groups_with_instance_count_disagreement']} repeated
observations; category-histogram disagreements occur in
{summary['agreement']['groups_with_category_histogram_disagreement']}.

## Chirality categories

Declared categories: {summary['coco']['categories_declared']}; populated
categories: {summary['coco']['categories_populated']}.

{_markdown_table(
    ['ID', 'Name', 'Instance count'],
    [
        (category_id, values['name'], values['count'])
        for category_id, values in summary['coco']['category_counts'].items()
    ],
)}

## Fixed resize fidelity audit

The only tested transform is 2048 -> {config.resize_audit_size} -> 2048 with
nearest-neighbor binary-mask resampling. Median lost-foreground fraction:
{summary['resize_fidelity']['lost_fraction']['median']}. No alternative input
resolution was tested in Phase 0.

## Representative train overlays

{_markdown_table(
    ['Reason', 'File', 'Overlay'],
    [(row['selection_reason'], row['file_name'], row['overlay_path']) for row in representative_rows],
)}
"""
    schema_text = f"""# Dataset Schema

## Raw layout

- Train images: `{config.train_images_dir.relative_to(config.project_root)}`
- Test images: `{config.test_images_dir.relative_to(config.project_root)}`
- Annotation JSON: `{config.annotation_path.relative_to(config.project_root)}`

## COCO-like annotation model

- `images`: string `id`, `file_name`, `url`, `width`, `height`, and
  `date_captured`. The prefix before `-` in `id` is retained as
  `annotation_batch_id`.
- `annotations`: UUID-like `id`, string `image_id`, polygon `segmentation`,
  `[x, y, width, height]` `bbox`, pixel `area`, `category_id`, `iscrowd`, and an
  auxiliary flat-coordinate `spine`.
- `categories`: four declared chirality labels.

Polygon rings use COCO's legal implicit closure. The audit constructs the
closing segment for topology checks but does not append or rewrite vertices.

{_markdown_table(['ID', 'Name'], sorted(category_names.items()))}

## Observation identity

`group_id` is the Unicode-normalized, case-folded filename stem. Every COCO
record remains addressable by `record_id`; records in the same group are
independent annotation variants, not duplicate files. `temporal_cluster_id` is
metadata for the later Phase 2 leakage policy and does not exclude any file.

## Phase 0 boundaries

There are no semantic-mask files or split manifests created by this audit.
Rasterization is in-memory and is used only for validation, pairwise agreement,
fixed-size fidelity measurement, and train-only representative overlays.
"""
    pair_rows = [
        (
            row["relation"],
            row["file_name_a"],
            row["file_name_b"],
            row["delta_seconds"],
        )
        for row in temporal_pairs
    ]
    leakage_text = f"""# Leakage Audit

## Exact overlap

{_markdown_table(
    ['Key', 'Train/test overlap'],
    [
        ('Filename', summary['overlap']['file_name']),
        ('Capture timestamp', summary['overlap']['capture_time']),
        ('SHA-256', summary['overlap']['sha256']),
    ],
)}

## Pairs within {config.temporal_window_seconds} seconds

{_markdown_table(['Relation', 'Observation A', 'Observation B', 'Seconds'], pair_rows)}

The cross-train/test pairs are recorded, not removed, moved, quarantined, or
excluded. Their exclusion policy is explicitly deferred to Phase 2 split
creation. Test images were inspected only for decode integrity, dimensions,
hashes, filenames, and capture timestamps; no test quality overlays or
preprocessing decisions were produced.
"""
    for report_path in (dataset_audit, dataset_schema, leakage_audit):
        report_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_audit.write_text(dataset_text, encoding="utf-8")
    dataset_schema.write_text(schema_text, encoding="utf-8")
    leakage_audit.write_text(leakage_text, encoding="utf-8")
    return dataset_audit, dataset_schema, leakage_audit


def _configure_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    for handler in list(LOGGER.handlers):
        handler.close()
        LOGGER.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    LOGGER.addHandler(stream_handler)


def run_audit(config: AuditConfig | str | Path) -> AuditResult:
    """Run the complete Phase 0 audit and write deterministic evidence files."""

    if not isinstance(config, AuditConfig):
        config = load_config(config)
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    config.evidence_dir.mkdir(parents=True, exist_ok=True)
    config.representative_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.evidence_dir / "phase0.log"
    _configure_logging(log_path)
    LOGGER.info("Starting Phase 0 audit with config %s", config.config_path)
    LOGGER.info("Raw root is read-only by policy: %s", config.raw_root)

    raw_before = snapshot_tree(config.raw_root)
    LOGGER.info("Snapshotted %d raw files", len(raw_before))
    image_rows, issues = _inspect_images(config, raw_before)
    LOGGER.info("Decoded %d images", len(image_rows))
    with config.annotation_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)

    groups, annotations_by_image, category_names, coco_issues, group_summaries = _validate_coco(
        coco, config, image_rows
    )
    issues.extend(coco_issues)
    records_by_id = {str(row["id"]): row for row in coco["images"]}
    issues.extend(
        _add_raster_area_issues(
            annotations_by_image, records_by_id, config.area_relative_tolerance
        )
    )
    LOGGER.info("Validated %d annotation records", len(coco["annotations"]))

    agreement_rows = _compute_agreement(groups, annotations_by_image)
    LOGGER.info("Computed %d annotation-variant comparisons", len(agreement_rows))
    resize_rows = _resize_fidelity(groups, annotations_by_image, config.resize_audit_size)
    LOGGER.info("Computed %d fixed-resize fidelity rows", len(resize_rows))

    temporal_pairs = find_temporal_pairs(image_rows, config.temporal_window_seconds)
    temporal_clusters = _temporal_clusters(image_rows, temporal_pairs)
    for image_row in image_rows:
        image_row["temporal_cluster_id"] = temporal_clusters.get(
            (str(image_row["split"]), str(image_row["file_name"])), ""
        )
    for group in group_summaries.values():
        group["temporal_cluster_id"] = temporal_clusters.get(("train", group["file_name"]), "")

    metrics = _representative_metrics(
        groups, annotations_by_image, agreement_rows, config
    )
    selections = _select_representatives(metrics, config.representative_count)
    representative_rows = _write_representative_overlays(
        selections, groups, annotations_by_image, config
    )
    LOGGER.info("Wrote %d train-only representative overlays", len(representative_rows))

    raw_after = snapshot_tree(config.raw_root)
    raw_unchanged = raw_before == raw_after
    if not raw_unchanged:
        before_keys, after_keys = set(raw_before), set(raw_after)
        changed = sorted(
            key
            for key in before_keys & after_keys
            if raw_before[key] != raw_after[key]
        )
        issues.append(
            _issue(
                "fatal",
                "raw_dataset_changed_during_audit",
                detail=json.dumps(
                    {
                        "added": sorted(after_keys - before_keys),
                        "removed": sorted(before_keys - after_keys),
                        "changed": changed,
                    },
                    sort_keys=True,
                ),
            )
        )

    issues.sort(
        key=lambda row: (
            str(row["severity"]),
            str(row["issue_code"]),
            str(row["file_name"]),
            str(row["image_id"]),
            str(row["annotation_id"]),
        )
    )
    category_counts = Counter(int(row["category_id"]) for row in coco["annotations"])
    repeated_groups = {key: value for key, value in groups.items() if len(value) > 1}
    disagree_instance_groups = {
        str(row["group_id"])
        for row in agreement_rows
        if not bool(row["instance_count_agrees"])
    }
    disagree_category_groups = {
        str(row["group_id"])
        for row in agreement_rows
        if not bool(row["category_histogram_agrees"])
    }
    train_rows = [row for row in image_rows if row["split"] == "train"]
    test_rows = [row for row in image_rows if row["split"] == "test"]
    for image_row in image_rows:
        image_row["dimensions"] = (
            f"{image_row['width']}x{image_row['height']}"
            if image_row.get("decode_ok")
            else ""
        )
    overlap = {}
    for key in ("file_name", "capture_time", "sha256"):
        overlap[key] = len(
            {str(row[key]) for row in train_rows if row[key]}
            & {str(row[key]) for row in test_rows if row[key]}
        )
    severity_counts = Counter(str(row["severity"]) for row in issues)
    resize_losses = [float(row["lost_fraction"]) for row in resize_rows]
    record_foreground_pixels = [
        float(row["foreground_pixels_original"]) for row in resize_rows
    ]
    record_foreground_fractions = [
        float(row["foreground_pixels_original"])
        / (float(row["source_width"]) * float(row["source_height"]))
        for row in resize_rows
    ]
    agreement_ious = [float(row["binary_iou"]) for row in agreement_rows]
    objects_per_record = [
        len(annotations_by_image.get(str(record["id"]), [])) for record in coco["images"]
    ]
    empty_record_count = sum(count == 0 for count in objects_per_record)
    empty_physical_count = sum(
        all(len(annotations_by_image.get(str(record["id"]), [])) == 0 for record in records)
        for records in groups.values()
    )
    instance_areas = [float(annotation["area"]) for annotation in coco["annotations"]]
    bbox_widths = [float(annotation["bbox"][2]) for annotation in coco["annotations"]]
    bbox_heights = [float(annotation["bbox"][3]) for annotation in coco["annotations"]]
    bbox_areas = [width * height for width, height in zip(bbox_widths, bbox_heights)]
    multiplicity_distribution = Counter(len(records) for records in groups.values())
    issue_code_counts = Counter(str(row["issue_code"]) for row in issues)
    duplicate_hashes = {
        "all": _duplicate_hash_statistics(image_rows),
        "train": _duplicate_hash_statistics(train_rows),
        "test": _duplicate_hash_statistics(test_rows),
    }
    total_raw_bytes = sum(int(item["size_bytes"]) for item in raw_before.values())
    raw_digest = hashlib.sha256(
        "".join(
            f"{name}\0{item['size_bytes']}\0{item['sha256']}\n"
            for name, item in sorted(raw_before.items())
        ).encode()
    ).hexdigest()
    summary: dict[str, Any] = {
        "phase": 0,
        "config": {
            "seed": config.seed,
            "representative_count": config.representative_count,
            "temporal_window_seconds": config.temporal_window_seconds,
            "resize_audit_size": config.resize_audit_size,
            "hash_algorithm": config.hash_algorithm,
            "allowed_image_extensions": list(config.allowed_image_extensions),
            "expected_mode": config.expected_mode,
            "verify_polygon_topology": config.verify_polygon_topology,
            "verify_area_consistency": config.verify_area_consistency,
            "verify_tight_bounding_boxes": config.verify_tight_bounding_boxes,
            "preserve_annotation_variants": config.preserve_annotation_variants,
        },
        "raw": {
            "root": config.raw_root.relative_to(config.project_root).as_posix(),
            "file_count": len(raw_before),
            "bytes": total_raw_bytes,
            "snapshot_sha256": raw_digest,
            "unchanged": raw_unchanged,
        },
        "images": {
            "total": len(image_rows),
            "train": len(train_rows),
            "test": len(test_rows),
            "decoded": sum(bool(row["decode_ok"]) for row in image_rows),
            "corrupt_or_undecodable": sum(not bool(row["decode_ok"]) for row in image_rows),
            "format_counts": _image_property_counts(image_rows, "format"),
            "mode_counts": _image_property_counts(image_rows, "mode"),
            "dimension_counts": _image_property_counts(image_rows, "dimensions"),
            "exact_duplicate_hashes": duplicate_hashes,
        },
        "coco": {
            "image_records": len(coco["images"]),
            "observation_groups": len(groups),
            "repeated_observation_groups": len(repeated_groups),
            "annotations": len(coco["annotations"]),
            "annotation_record_multiplicity": {
                str(count): groups_at_count
                for count, groups_at_count in sorted(multiplicity_distribution.items())
            },
            "objects_per_image_record": _distribution(objects_per_record),
            "empty_image_records": empty_record_count,
            "empty_physical_observations": empty_physical_count,
            "categories_declared": len(category_names),
            "categories_populated": sum(
                category_counts.get(category_id, 0) > 0 for category_id in category_names
            ),
            "category_counts": {
                str(category_id): {
                    "name": category_names[category_id],
                    "count": category_counts.get(category_id, 0),
                }
                for category_id in sorted(category_names)
            },
        },
        "stored_instance_geometry": {
            "foreground_area_pixels": _distribution(instance_areas),
            "bbox_width_pixels": _distribution(bbox_widths),
            "bbox_height_pixels": _distribution(bbox_heights),
            "bbox_area_pixels": _distribution(bbox_areas),
        },
        "per_record_foreground": {
            "union_pixels": _distribution(record_foreground_pixels),
            "fraction_of_image": _distribution(record_foreground_fractions),
        },
        "missing_references": {
            "train_images_without_coco_record": issue_code_counts.get(
                "train_image_without_coco_record", 0
            ),
            "coco_filenames_without_physical_train_image": issue_code_counts.get(
                "coco_record_without_train_image", 0
            ),
            "annotations_without_image_record": issue_code_counts.get(
                "annotation_references_missing_image_record", 0
            ),
        },
        "issues": {
            "total": len(issues),
            "by_severity": dict(sorted(severity_counts.items())),
            "by_code": dict(sorted(issue_code_counts.items())),
        },
        "agreement": {
            "pairwise_comparisons": len(agreement_rows),
            "binary_iou": _distribution(agreement_ious),
            "groups_with_instance_count_disagreement": len(disagree_instance_groups),
            "groups_with_category_histogram_disagreement": len(disagree_category_groups),
        },
        "resize_fidelity": {
            "records": len(resize_rows),
            "lost_fraction": _distribution(resize_losses),
        },
        "overlap": overlap,
        "temporal_pairs": dict(
            sorted(Counter(str(row["relation"]) for row in temporal_pairs).items())
        ),
        "representative_overlays": len(representative_rows),
        "phase_gate": {
            "dataset_integrity_passed": severity_counts.get("fatal", 0) == 0,
            "fatal_issue_count": severity_counts.get("fatal", 0),
            "phase1_started": False,
        },
    }

    file_inventory_rows: list[dict[str, Any]] = []
    image_paths = {str(row["relative_path"]): row for row in image_rows}
    for relative_path, item in sorted(raw_before.items()):
        image = image_paths.get(relative_path)
        if image:
            file_inventory_rows.append(
                {
                    "relative_path": relative_path,
                    "kind": "image",
                    "split": image["split"],
                    "size_bytes": item["size_bytes"],
                    "sha256": item["sha256"],
                    "decode_ok": image["decode_ok"],
                    "width": image["width"],
                    "height": image["height"],
                    "mode": image["mode"],
                    "format": image["format"],
                    "capture_time": image["capture_time"],
                    "error": image["error"],
                }
            )
        else:
            file_inventory_rows.append(
                {
                    "relative_path": relative_path,
                    "kind": "annotation" if (config.raw_root / relative_path) == config.annotation_path else "other",
                    "split": "train" if relative_path.startswith("train/") else "test" if relative_path.startswith("test/") else "",
                    "size_bytes": item["size_bytes"],
                    "sha256": item["sha256"],
                    "decode_ok": "",
                    "width": "",
                    "height": "",
                    "mode": "",
                    "format": "",
                    "capture_time": "",
                    "error": "",
                }
            )

    observation_rows = []
    for group in group_summaries.values():
        observation_rows.append(
            {
                **group,
                "record_ids": json.dumps(group["record_ids"]),
                "annotation_batch_ids": json.dumps(group["annotation_batch_ids"]),
                "instance_counts": json.dumps(group["instance_counts"]),
                "category_histograms": json.dumps(group["category_histograms"], sort_keys=True),
            }
        )

    generated: list[Path] = [log_path]
    evidence_specs: list[tuple[Path, Sequence[Mapping[str, Any]], Sequence[str]]] = [
        (
            config.evidence_dir / "file_inventory.csv",
            file_inventory_rows,
            [
                "relative_path",
                "kind",
                "split",
                "size_bytes",
                "sha256",
                "decode_ok",
                "width",
                "height",
                "mode",
                "format",
                "capture_time",
                "error",
            ],
        ),
        (
            config.evidence_dir / "image_checksums.csv",
            image_rows,
            [
                "split",
                "file_name",
                "relative_path",
                "size_bytes",
                "sha256",
                "capture_time",
                "temporal_cluster_id",
            ],
        ),
        (
            config.evidence_dir / "annotation_issues.csv",
            issues,
            [
                "severity",
                "issue_code",
                "image_id",
                "annotation_id",
                "group_id",
                "file_name",
                "detail",
            ],
        ),
        (
            config.evidence_dir / "annotation_agreement.csv",
            agreement_rows,
            [
                "group_id",
                "file_name",
                "record_id_a",
                "record_id_b",
                "annotation_batch_a",
                "annotation_batch_b",
                "instance_count_a",
                "instance_count_b",
                "instance_count_agrees",
                "category_histogram_a",
                "category_histogram_b",
                "category_histogram_agrees",
                "foreground_pixels_a",
                "foreground_pixels_b",
                "intersection_pixels",
                "union_pixels",
                "binary_iou",
                "binary_dice",
            ],
        ),
        (
            config.evidence_dir / "observation_groups.csv",
            observation_rows,
            [
                "group_id",
                "file_name",
                "capture_time",
                "width",
                "height",
                "sha256",
                "record_count",
                "record_ids",
                "annotation_batch_ids",
                "instance_counts",
                "category_histograms",
                "temporal_cluster_id",
            ],
        ),
        (
            config.evidence_dir / "temporal_pairs.csv",
            temporal_pairs,
            [
                "relation",
                "split_a",
                "file_name_a",
                "capture_time_a",
                "split_b",
                "file_name_b",
                "capture_time_b",
                "delta_seconds",
            ],
        ),
        (
            config.evidence_dir / "resize_fidelity.csv",
            resize_rows,
            [
                "group_id",
                "file_name",
                "record_id",
                "source_width",
                "source_height",
                "audit_width",
                "audit_height",
                "foreground_pixels_original",
                "foreground_pixels_restored",
                "lost_foreground_pixels",
                "gained_foreground_pixels",
                "lost_fraction",
                "binary_iou",
            ],
        ),
        (
            config.evidence_dir / "representative_selection.csv",
            representative_rows,
            [
                "rank",
                "selection_reason",
                "selection_score",
                "group_id",
                "file_name",
                "record_ids",
                "overlay_path",
            ],
        ),
    ]
    for output_path, rows, fields in evidence_specs:
        _write_csv(output_path, rows, fields)
        generated.append(output_path)

    summary_path = config.evidence_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    generated.append(summary_path)
    generated.extend(config.representative_dir / row["overlay_path"].split("/")[-1] for row in representative_rows)
    generated.extend(
        _write_reports(
            config, summary, issues, temporal_pairs, category_names, representative_rows
        )
    )
    LOGGER.info(
        "Phase 0 dataset integrity result: %s (%d fatal issues, %d warnings)",
        "PASS" if severity_counts.get("fatal", 0) == 0 else "BLOCKED",
        severity_counts.get("fatal", 0),
        severity_counts.get("warning", 0),
    )
    return AuditResult(
        summary=summary,
        generated_files=tuple(generated),
        fatal_count=severity_counts.get("fatal", 0),
    )
