"""Focused unit and deliberate-leakage tests for the Phase 2 grouped split."""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from filament_pipeline.data import grouped_split as split  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2.toml"
CANONICAL_PATH = (
    PROJECT_ROOT / "data_processed" / "canonical" / "canonical_manifest.parquet"
)


class SplitConfigAndGroupingTests(unittest.TestCase):
    """Exercise configuration, physical aggregation, selection, and derivation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = split.load_split_config(CONFIG_PATH)
        cls.canonical_rows = pq.read_table(CANONICAL_PATH).to_pylist()
        cls.group_summaries = split.build_physical_group_summaries(
            cls.canonical_rows, cls.config
        )
        cls.selected_groups, cls.selection_metadata = split.select_grouped_assignments(
            cls.group_summaries, cls.config
        )
        cls.manifests = split.derive_record_manifests(
            cls.canonical_rows, cls.selected_groups, cls.config
        )

    def _assert_modified_config_rejected(self, old: str, new: str) -> None:
        template = CONFIG_PATH.read_text(encoding="utf-8")
        template = template.replace(
            'project_root = ".."', f'project_root = "{PROJECT_ROOT.as_posix()}"', 1
        )
        self.assertIn(old, template)
        template = template.replace(old, new, 1)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "phase2.toml"
            path.write_text(template, encoding="utf-8")
            with self.assertRaises((split.SplitValidationError, FileNotFoundError)):
                split.load_split_config(path)

    def test_config_resolves_paths_and_enforces_the_frozen_policy(self) -> None:
        config = self.config
        self.assertEqual(config.project_root, PROJECT_ROOT)
        self.assertEqual(config.seed, 2026)
        self.assertEqual(config.policy_version, "phase2-grouped-temporal-v1")
        self.assertEqual(config.expected_canonical_records, 1334)
        self.assertEqual(config.expected_labeled_records, 1154)
        self.assertEqual(config.expected_labeled_groups, 707)
        self.assertEqual(config.expected_test_records, 180)
        self.assertEqual(config.expected_quarantine_groups, 3)
        self.assertEqual(config.expected_eligible_groups, 704)
        self.assertEqual(config.expected_source_annotations, 8199)
        self.assertEqual(
            config.expected_validation_assignment_sha256,
            "5dc2a4481ce3c58c7bfb5114842ed9146588189638ac4ac1c6e4abe75bfdc2d8",
        )
        self.assertEqual(config.target_validation_fraction, 0.15)
        self.assertEqual(config.min_validation_fraction, 0.14)
        self.assertEqual(config.max_validation_fraction, 0.16)
        self.assertTrue(config.verify_reproducible_build)
        self.assertFalse(config.output_dir.is_relative_to(config.raw_root))
        self.assertEqual(len(config.output_names), 13)

    def test_config_rejects_relaxed_safeguards_and_outputs_under_raw(self) -> None:
        changes = (
            ("seed = 2026", "seed = 2027"),
            ('hash_algorithm = "sha256"', 'hash_algorithm = "md5"'),
            ("expected_quarantine_groups = 3", "expected_quarantine_groups = 2"),
            ("expected_eligible_groups = 704", "expected_eligible_groups = 705"),
            ("min_validation_fraction = 0.14", "min_validation_fraction = 0.13"),
            ("max_validation_fraction = 0.16", "max_validation_fraction = 0.17"),
            ("candidate_count = 4096", "candidate_count = 1"),
            (
                'expected_validation_assignment_sha256 = "5dc2a4481ce3c58c7bfb5114842ed9146588189638ac4ac1c6e4abe75bfdc2d8"',
                'expected_validation_assignment_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"',
            ),
            ("verify_reproducible_build = true", "verify_reproducible_build = false"),
            (
                'canonical_manifest_parquet = "data_processed/canonical/canonical_manifest.parquet"',
                'canonical_manifest_parquet = "splits/development_train_manifest.parquet"',
            ),
            ('output_dir = "splits"', 'output_dir = "MAGFiLO_1.0_Kaggle_2026/splits"'),
        )
        for old, new in changes:
            with self.subTest(setting=old):
                self._assert_modified_config_rejected(old, new)

    def test_group_summaries_have_exact_granularity_and_supported_aggregates(self) -> None:
        groups = self.group_summaries
        self.assertEqual(len(groups), 887)
        self.assertEqual(len({row["group_id"] for row in groups}), 887)
        self.assertEqual(
            Counter(row["dataset_partition"] for row in groups),
            {"train": 707, "test": 180},
        )
        self.assertEqual(
            sum(
                int(row["source_record_count"])
                for row in groups
                if row["dataset_partition"] == "train"
            ),
            1154,
        )

        repeated = next(
            row
            for row in groups
            if row["dataset_partition"] == "train"
            and int(row["source_record_count"]) > 1
        )
        source_rows = [
            row
            for row in self.canonical_rows
            if row["group_id"] == repeated["group_id"]
        ]
        self.assertEqual(repeated["annotation_variant_count"], len(source_rows))
        self.assertEqual(repeated["source_record_count"], len(source_rows))
        self.assertEqual(
            repeated["median_instance_count"],
            statistics.median(row["instance_count"] for row in source_rows),
        )
        self.assertAlmostEqual(
            repeated["median_foreground_fraction"],
            statistics.median(
                row["foreground_fraction_from_annotations"] for row in source_rows
            ),
        )
        self.assertEqual(
            repeated["median_polygon_vertex_count"],
            statistics.median(
                row["total_polygon_vertex_count"] for row in source_rows
            ),
        )

    def test_official_test_content_is_not_used_for_distribution_aggregates(self) -> None:
        test_groups = [
            row
            for row in self.group_summaries
            if row["dataset_partition"] == "test"
        ]
        self.assertEqual(len(test_groups), 180)
        for row in test_groups:
            self.assertIsNone(row["median_instance_count"])
            self.assertIsNone(row["median_foreground_fraction"])
            self.assertIsNone(row["median_polygon_vertex_count"])
            for category_id in range(1, 5):
                self.assertIsNone(row[f"category_{category_id}_proportion"])

    def test_candidate_selection_is_stable_grouped_and_quarantines_exactly_three(self) -> None:
        second, second_metadata = split.select_grouped_assignments(
            self.group_summaries, self.config
        )
        self.assertEqual(second, self.selected_groups)
        self.assertEqual(second_metadata, self.selection_metadata)
        counts = Counter(row["split"] for row in self.selected_groups)
        self.assertEqual(counts["quarantine_test_temporal"], 3)
        self.assertEqual(counts["official_test"], 180)
        self.assertEqual(counts["development_train"] + counts["validation"], 704)
        self.assertGreaterEqual(counts["validation"] / 704, 0.14)
        self.assertLessEqual(counts["validation"] / 704, 0.16)

        cluster_splits: dict[str, set[str]] = defaultdict(set)
        for row in self.selected_groups:
            if row["split"] in {"development_train", "validation"}:
                cluster_splits[row["temporal_cluster_60s_id"]].add(row["split"])
        self.assertTrue(all(len(values) == 1 for values in cluster_splits.values()))
        self.assertEqual(
            {row["deterministic_assignment_seed"] for row in self.selected_groups},
            {2026},
        )

    def test_record_derivation_preserves_schema_order_variants_and_split_values(self) -> None:
        assignment = {row["group_id"]: row["split"] for row in self.selected_groups}
        all_derived = [row for rows in self.manifests.values() for row in rows]
        self.assertEqual(len(all_derived), 1334)
        self.assertEqual(len({row["record_id"] for row in all_derived}), 1334)
        for name, rows in self.manifests.items():
            self.assertTrue(all(tuple(row) == split.RECORD_MANIFEST_COLUMNS for row in rows))
            self.assertTrue(all(row["split"] == name for row in rows))
            expected_ids = [
                row["record_id"]
                for row in self.canonical_rows
                if assignment[row["group_id"]] == name
            ]
            self.assertEqual([row["record_id"] for row in rows], expected_ids)


class DeliberateLeakageValidationTests(unittest.TestCase):
    """Prove the public Phase 2 validator fails closed on deliberate leakage."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = split.load_split_config(CONFIG_PATH)
        cls.canonical_rows = pq.read_table(CANONICAL_PATH).to_pylist()
        summaries = split.build_physical_group_summaries(
            cls.canonical_rows, cls.config
        )
        cls.group_rows, _ = split.select_grouped_assignments(summaries, cls.config)
        cls.manifests = split.derive_record_manifests(
            cls.canonical_rows, cls.group_rows, cls.config
        )

    def _validate(
        self,
        group_rows: object | None = None,
        manifests: object | None = None,
    ) -> None:
        split.validate_split_outputs(
            self.config,
            self.canonical_rows,
            self.group_rows if group_rows is None else group_rows,
            self.manifests if manifests is None else manifests,
        )

    @staticmethod
    def _changed_split(
        group_rows: object, group_id: str, new_split: str
    ) -> tuple[dict[str, object], ...]:
        changed: list[dict[str, object]] = []
        for source in group_rows:
            row = dict(source)
            if row["group_id"] == group_id:
                row["split"] = new_split
            changed.append(row)
        return tuple(changed)

    def test_generated_assignments_pass_the_public_validator(self) -> None:
        self._validate()

    def test_validator_rejects_derived_group_summary_or_order_tampering(self) -> None:
        for field, value in (
            ("source_record_count", 999),
            ("annotation_variant_count", 999),
            ("median_instance_count", 999.0),
            ("median_foreground_fraction", 0.999),
            ("category_1_proportion", 0.999),
        ):
            with self.subTest(field=field):
                changed = [dict(row) for row in self.group_rows]
                target = next(
                    row for row in changed if row["dataset_partition"] == "train"
                )
                target[field] = value
                with self.assertRaisesRegex(
                    split.SplitValidationError, "differs from canonical field"
                ):
                    self._validate(group_rows=changed)

        with self.assertRaisesRegex(split.SplitValidationError, "row ordering"):
            self._validate(group_rows=tuple(reversed(self.group_rows)))

    def test_validator_rejects_a_record_deliberately_leaked_across_splits(self) -> None:
        changed = {name: list(rows) for name, rows in self.manifests.items()}
        leaked = dict(changed["validation"][0])
        leaked["split"] = "development_train"
        changed["development_train"].append(leaked)
        with self.assertRaisesRegex(
            split.SplitValidationError,
            "group_id crosses splits|physical_image_id crosses splits|image hash crosses splits|labeled record partition",
        ):
            self._validate(manifests=changed)

    def test_validator_rejects_a_deliberately_split_temporal_cluster(self) -> None:
        by_cluster: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in self.group_rows:
            if row["split"] in {"development_train", "validation"}:
                by_cluster[row["temporal_cluster_60s_id"]].append(row)
        cluster = next(rows for rows in by_cluster.values() if len(rows) > 1)
        source = cluster[0]
        opposite = (
            "validation"
            if source["split"] == "development_train"
            else "development_train"
        )
        changed_groups = self._changed_split(
            self.group_rows, str(source["group_id"]), opposite
        )
        changed_manifests = split.derive_record_manifests(
            self.canonical_rows, changed_groups, self.config
        )
        with self.assertRaisesRegex(split.SplitValidationError, "temporal cluster"):
            self._validate(changed_groups, changed_manifests)

    def test_validator_rejects_physical_id_and_hash_cross_split_leakage(self) -> None:
        for field, expected_message in (
            ("physical_image_id", "physical_image_id|canonical"),
            ("image_sha256", "image hash|canonical"),
        ):
            with self.subTest(field=field):
                changed = {name: [dict(row) for row in rows] for name, rows in self.manifests.items()}
                changed["validation"][0][field] = changed["development_train"][0][field]
                with self.assertRaisesRegex(split.SplitValidationError, expected_message):
                    self._validate(manifests=changed)

    def test_validator_rejects_quarantine_escape_and_official_test_contamination(self) -> None:
        quarantine = next(
            row
            for row in self.group_rows
            if row["split"] == "quarantine_test_temporal"
        )
        changed_groups = self._changed_split(
            self.group_rows, str(quarantine["group_id"]), "development_train"
        )
        changed_manifests = split.derive_record_manifests(
            self.canonical_rows, changed_groups, self.config
        )
        with self.assertRaisesRegex(split.SplitValidationError, "quarantine"):
            self._validate(changed_groups, changed_manifests)

        official = next(
            row for row in self.group_rows if row["split"] == "official_test"
        )
        changed_groups = self._changed_split(
            self.group_rows, str(official["group_id"]), "validation"
        )
        changed_manifests = split.derive_record_manifests(
            self.canonical_rows, changed_groups, self.config
        )
        with self.assertRaisesRegex(split.SplitValidationError, "official test"):
            self._validate(changed_groups, changed_manifests)

    def test_validator_rejects_annotation_variant_and_instance_relationship_loss(self) -> None:
        changed = {name: [dict(row) for row in rows] for name, rows in self.manifests.items()}
        changed["development_train"] = changed["development_train"][:-1]
        with self.assertRaisesRegex(
            split.SplitValidationError, "labeled record partition|variant"
        ):
            self._validate(manifests=changed)

        changed = {name: [dict(row) for row in rows] for name, rows in self.manifests.items()}
        target = next(
            row
            for name in ("development_train", "validation", "quarantine_test_temporal")
            for row in changed[name]
            if json.loads(row["source_annotation_ids"])
        )
        target["source_annotation_ids"] = "[]"
        with self.assertRaisesRegex(
            split.SplitValidationError, "annotation|instance|canonical"
        ):
            self._validate(manifests=changed)


if __name__ == "__main__":
    unittest.main()
