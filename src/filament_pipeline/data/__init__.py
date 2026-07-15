"""Dataset inspection and preparation utilities.

Phase 0 exposes inspection only.  Split creation and annotation conversion do
not belong in this package until their later phase gates are approved.
"""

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
    "AuditConfig",
    "AuditResult",
    "PolygonCheck",
    "build_observation_groups",
    "find_temporal_pairs",
    "load_config",
    "parse_capture_time",
    "run_audit",
    "validate_polygon",
]
