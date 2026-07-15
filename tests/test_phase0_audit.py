"""Unit tests for the read-only Phase 0 audit helpers."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from filament_pipeline.data.phase0_audit import (  # noqa: E402
    AuditResult,
    _discover_images,
    _distribution,
    build_observation_groups,
    find_temporal_pairs,
    load_config,
    normalize_group_id,
    parse_capture_time,
    validate_polygon,
)


class ConfigAndIdentityTests(unittest.TestCase):
    def _load_modified_config(self, old: str, new: str) -> object:
        template = (PROJECT_ROOT / "configs" / "phase0.toml").read_text(encoding="utf-8")
        template = template.replace(
            'project_root = ".."', f'project_root = "{PROJECT_ROOT}"', 1
        )
        self.assertIn(old, template)
        template = template.replace(old, new, 1)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "phase0.toml"
            path.write_text(template, encoding="utf-8")
            return load_config(path)

    def test_config_resolves_to_project_and_keeps_test_visuals_disabled(self) -> None:
        config = load_config(PROJECT_ROOT / "configs" / "phase0.toml")
        self.assertEqual(config.project_root, PROJECT_ROOT)
        self.assertTrue(config.verify_test_decode)
        self.assertFalse(config.allow_test_visual_analysis)
        self.assertFalse(config.reports_dir.is_relative_to(config.raw_root))

    def test_config_wires_all_audit_safeguards_and_report_paths(self) -> None:
        config = load_config(PROJECT_ROOT / "configs" / "phase0.toml")
        self.assertEqual(config.hash_algorithm, "sha256")
        self.assertEqual(config.allowed_image_extensions, (".jpeg", ".jpg"))
        self.assertEqual(config.expected_mode, "L")
        self.assertTrue(config.verify_polygon_topology)
        self.assertTrue(config.verify_area_consistency)
        self.assertTrue(config.verify_tight_bounding_boxes)
        self.assertTrue(config.preserve_annotation_variants)
        self.assertEqual(config.dataset_audit_report, PROJECT_ROOT / "reports/DATASET_AUDIT.md")
        self.assertEqual(config.dataset_schema_report, PROJECT_ROOT / "reports/DATASET_SCHEMA.md")
        self.assertEqual(config.leakage_audit_report, PROJECT_ROOT / "reports/LEAKAGE_AUDIT.md")
        for report_path in (
            config.dataset_audit_report,
            config.dataset_schema_report,
            config.leakage_audit_report,
        ):
            self.assertFalse(report_path.is_relative_to(config.raw_root))

    def test_config_rejects_relaxed_required_safeguards(self) -> None:
        relaxations = (
            ('hash_algorithm = "sha256"', 'hash_algorithm = "md5"'),
            ("verify_polygon_topology = true", "verify_polygon_topology = false"),
            ("verify_area_consistency = true", "verify_area_consistency = false"),
            ("verify_tight_bounding_boxes = true", "verify_tight_bounding_boxes = false"),
            ("preserve_annotation_variants = true", "preserve_annotation_variants = false"),
        )
        for old, new in relaxations:
            with self.subTest(setting=old), self.assertRaises(ValueError):
                self._load_modified_config(old, new)

    def test_config_rejects_each_report_path_inside_raw_root(self) -> None:
        unsafe_paths = (
            (
                'dataset_audit_report = "reports/DATASET_AUDIT.md"',
                'dataset_audit_report = "MAGFiLO_1.0_Kaggle_2026/audit.md"',
            ),
            (
                'dataset_schema_report = "reports/DATASET_SCHEMA.md"',
                'dataset_schema_report = "MAGFiLO_1.0_Kaggle_2026/schema.md"',
            ),
            (
                'leakage_audit_report = "reports/LEAKAGE_AUDIT.md"',
                'leakage_audit_report = "MAGFiLO_1.0_Kaggle_2026/leakage.md"',
            ),
        )
        for old, new in unsafe_paths:
            with self.subTest(setting=old), self.assertRaises(ValueError):
                self._load_modified_config(old, new)

    def test_image_discovery_uses_configured_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for name in ("kept.jpeg", "also-kept.JPG", "excluded.png"):
                (root / name).touch()
            discovered = _discover_images(root, (".jpeg", ".jpg"))
        self.assertEqual([path.name for path in discovered], ["also-kept.JPG", "kept.jpeg"])

    def test_capture_time_parser_accepts_filename_prefix_only(self) -> None:
        captured = parse_capture_time("20201228202430Ch.jpeg")
        self.assertIsNotNone(captured)
        self.assertEqual(captured.isoformat(), "2020-12-28T20:24:30")
        self.assertIsNone(parse_capture_time("not-a-timestamp.jpeg"))

    def test_group_identity_normalizes_case_and_suffix(self) -> None:
        self.assertEqual(normalize_group_id("Observation.JPEG"), "observation")

    def test_grouping_preserves_independent_records(self) -> None:
        records = [
            {"id": "batch-b", "file_name": "same.jpeg"},
            {"id": "batch-a", "file_name": "same.jpeg"},
            {"id": "other", "file_name": "other.jpeg"},
        ]
        groups = build_observation_groups(records)
        self.assertEqual(set(groups), {"same", "other"})
        self.assertEqual([row["id"] for row in groups["same"]], ["batch-a", "batch-b"])


class TemporalLeakageTests(unittest.TestCase):
    def test_temporal_window_is_inclusive_and_cross_pair_is_train_first(self) -> None:
        observations = [
            {"split": "test", "file_name": "20200101000000Ah.jpeg"},
            {"split": "train", "file_name": "20200101000100Bh.jpeg"},
            {"split": "train", "file_name": "20200101000300Ch.jpeg"},
        ]
        pairs = find_temporal_pairs(observations, threshold_seconds=60)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["relation"], "cross_train_test")
        self.assertEqual(pairs[0]["split_a"], "train")
        self.assertEqual(pairs[0]["split_b"], "test")
        self.assertEqual(pairs[0]["delta_seconds"], 60)

    def test_duplicate_record_identity_does_not_duplicate_temporal_pairs(self) -> None:
        observation = {"split": "train", "file_name": "20200101000000Ah.jpeg"}
        pairs = find_temporal_pairs(
            [observation, dict(observation), {"split": "train", "file_name": "20200101000020Bh.jpeg"}]
        )
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["relation"], "within_train")


class GeometryTests(unittest.TestCase):
    def test_valid_open_coco_ring_is_not_rejected_for_implicit_closure(self) -> None:
        check = validate_polygon([1, 1, 5, 1, 5, 5, 1, 5], width=10, height=10)
        self.assertTrue(check.valid)
        self.assertFalse(check.explicitly_closed)
        self.assertEqual(check.issue_codes, ())
        self.assertEqual(check.area, 16.0)

    def test_self_intersection_and_out_of_bounds_are_reported(self) -> None:
        self_intersection = validate_polygon(
            [1, 1, 5, 5, 1, 5, 5, 1], width=10, height=10
        )
        self.assertFalse(self_intersection.valid)
        self.assertIn("invalid_polygon_topology", self_intersection.issue_codes)

        out_of_bounds = validate_polygon([-1, 1, 5, 1, 5, 5], width=10, height=10)
        self.assertIn("coordinate_out_of_bounds", out_of_bounds.issue_codes)


class ResultAndSummaryHelperTests(unittest.TestCase):
    def test_distribution_is_deterministic_and_handles_empty_input(self) -> None:
        self.assertEqual(
            _distribution([]),
            {"count": 0, "min": None, "median": None, "mean": None, "max": None},
        )
        self.assertEqual(
            _distribution([1.0, 2.0, 9.0]),
            {"count": 3, "min": 1.0, "median": 2.0, "mean": 4.0, "max": 9.0},
        )

    def test_audit_result_gate_reflects_fatal_count(self) -> None:
        self.assertTrue(AuditResult({}, (), 0).passed_integrity_gate)
        self.assertFalse(AuditResult({}, (), 1).passed_integrity_gate)


if __name__ == "__main__":
    unittest.main()
