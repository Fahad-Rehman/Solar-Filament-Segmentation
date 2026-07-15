"""Dataset audit and canonical-manifest utilities.

Phase 1 adds record-preserving canonicalization only. Split creation and
annotation conversion remain outside this package until later phase gates.
"""

from .canonical_manifest import (
    FIELD_SPECS,
    MANIFEST_COLUMNS,
    TEST_FORBIDDEN_CONTENT_FIELDS,
    ManifestBuildResult,
    ManifestConfig,
    ManifestValidationError,
    build_canonical_manifest,
    extract_annotation_batch_id,
    load_manifest_config,
    stable_annotation_set_id,
    stable_group_id,
    stable_physical_image_id,
    stable_record_id,
)

from .phase0_audit import (
    AuditConfig,
    AuditResult,
    PolygonCheck,
    build_observation_groups,
    find_temporal_pairs,
    load_config,
    parse_capture_time,
    run_audit,
    validate_polygon,
)

__all__ = [
    "FIELD_SPECS",
    "MANIFEST_COLUMNS",
    "TEST_FORBIDDEN_CONTENT_FIELDS",
    "AuditConfig",
    "AuditResult",
    "ManifestBuildResult",
    "ManifestConfig",
    "ManifestValidationError",
    "PolygonCheck",
    "build_canonical_manifest",
    "build_observation_groups",
    "extract_annotation_batch_id",
    "find_temporal_pairs",
    "load_config",
    "load_manifest_config",
    "parse_capture_time",
    "run_audit",
    "stable_annotation_set_id",
    "stable_group_id",
    "stable_physical_image_id",
    "stable_record_id",
    "validate_polygon",
]
