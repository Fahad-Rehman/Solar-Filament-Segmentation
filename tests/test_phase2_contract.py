"""End-to-end contract tests for the frozen Phase 2 development split."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import unittest
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from filament_pipeline.data import canonical_manifest as canonical  # noqa: E402
from filament_pipeline.data import grouped_split as split  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2.toml"
RAW_ROOT = PROJECT_ROOT / "MAGFiLO_1.0_Kaggle_2026"
ANNOTATION_PATH = (
    RAW_ROOT / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
)
CANONICAL_DIR = PROJECT_ROOT / "data_processed" / "canonical"
SPLIT_DIR = PROJECT_ROOT / "splits"
REGISTRY_PATH = PROJECT_ROOT / "EXPERIMENT_REGISTRY.csv"

EXPECTED_OUTPUTS = {
    "group_assignments.csv",
    "group_assignments.parquet",
    "development_train_manifest.csv",
    "development_train_manifest.parquet",
    "validation_manifest.csv",
    "validation_manifest.parquet",
    "quarantine_test_temporal_manifest.csv",
    "quarantine_test_temporal_manifest.parquet",
    "official_test_manifest.csv",
    "official_test_manifest.parquet",
    "split_summary.json",
    "split_schema.json",
    "split_checksums.json",
}
LABELED_SPLITS = (
    "development_train",
    "validation",
    "quarantine_test_temporal",
)
ALL_SPLITS = LABELED_SPLITS + ("official_test",)
EXPECTED_RAW_SHA256 = (
    "b59840e0866f6ba879562f9e02c6bdf9405923c1d9b484b994757130a4a41811"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or ()), list(reader)


class Phase2SplitContractTests(unittest.TestCase):
    """Reconcile every Phase 2 artifact with canonical and raw evidence."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = split.load_split_config(CONFIG_PATH)
        cls.canonical_rows = pq.read_table(
            CANONICAL_DIR / "canonical_manifest.parquet"
        ).to_pylist()
        cls.canonical_train = [
            row for row in cls.canonical_rows if row["dataset_partition"] == "train"
        ]
        cls.canonical_test = [
            row for row in cls.canonical_rows if row["dataset_partition"] == "test"
        ]
        cls.assignments = pq.read_table(
            SPLIT_DIR / "group_assignments.parquet"
        ).to_pylist()
        cls.manifests = {
            name: pq.read_table(SPLIT_DIR / f"{name}_manifest.parquet").to_pylist()
            for name in ALL_SPLITS
        }
        cls.assignment_by_group = {
            row["group_id"]: row for row in cls.assignments
        }
        with ANNOTATION_PATH.open("r", encoding="utf-8") as handle:
            cls.coco = json.load(handle)
        with (SPLIT_DIR / "split_summary.json").open("r", encoding="utf-8") as handle:
            cls.summary = json.load(handle)
        with (SPLIT_DIR / "split_schema.json").open("r", encoding="utf-8") as handle:
            cls.schema = json.load(handle)
        with (SPLIT_DIR / "split_checksums.json").open("r", encoding="utf-8") as handle:
            cls.checksums = json.load(handle)

    def test_exact_outputs_source_records_and_physical_group_counts(self) -> None:
        published = {
            path.name
            for path in SPLIT_DIR.iterdir()
            if path.is_file() and path.name != ".gitkeep"
        }
        self.assertEqual(published, EXPECTED_OUTPUTS)
        self.assertEqual(len(self.canonical_train), 1154)
        self.assertEqual(len(self.canonical_test), 180)
        self.assertEqual(len(self.assignments), 887)
        self.assertEqual(len(self.assignment_by_group), 887)

        train_assignments = [
            row for row in self.assignments if row["dataset_partition"] == "train"
        ]
        test_assignments = [
            row for row in self.assignments if row["dataset_partition"] == "test"
        ]
        self.assertEqual(len(train_assignments), 707)
        self.assertEqual(len(test_assignments), 180)
        assignment_counts = Counter(row["split"] for row in self.assignments)
        self.assertEqual(assignment_counts["quarantine_test_temporal"], 3)
        self.assertEqual(assignment_counts["official_test"], 180)
        self.assertEqual(
            assignment_counts["development_train"]
            + assignment_counts["validation"],
            704,
        )
        self.assertEqual(sum(len(self.manifests[name]) for name in LABELED_SPLITS), 1154)
        self.assertEqual(len(self.manifests["official_test"]), 180)

    def test_quarantine_groups_and_all_their_annotation_variants_are_preserved(self) -> None:
        expected_groups = {
            row["group_id"]
            for row in self.canonical_train
            if row["is_temporally_connected_to_test"]
        }
        actual_groups = {
            row["group_id"]
            for row in self.assignments
            if row["split"] == "quarantine_test_temporal"
        }
        self.assertEqual(len(expected_groups), 3)
        self.assertEqual(actual_groups, expected_groups)

        expected_records = {
            row["record_id"]
            for row in self.canonical_train
            if row["group_id"] in expected_groups
        }
        actual_records = {
            row["record_id"]
            for row in self.manifests["quarantine_test_temporal"]
        }
        self.assertEqual(actual_records, expected_records)
        for group_id in expected_groups:
            canonical_group = [
                row for row in self.canonical_train if row["group_id"] == group_id
            ]
            quarantine_group = [
                row
                for row in self.manifests["quarantine_test_temporal"]
                if row["group_id"] == group_id
            ]
            self.assertEqual(len(quarantine_group), len(canonical_group))
            self.assertEqual(
                len(quarantine_group), canonical_group[0]["annotation_variant_count"]
            )

    def test_validation_fraction_is_within_the_authorized_range(self) -> None:
        validation_groups = sum(
            row["split"] == "validation" for row in self.assignments
        )
        fraction = validation_groups / 704
        self.assertGreaterEqual(fraction, 0.14)
        self.assertLessEqual(fraction, 0.16)
        self.assertAlmostEqual(self.summary["validation_fraction"], fraction, places=15)

    def test_labeled_records_and_all_source_instance_relationships_partition_once(self) -> None:
        canonical_ids = [row["record_id"] for row in self.canonical_train]
        partition_ids = [
            row["record_id"]
            for name in LABELED_SPLITS
            for row in self.manifests[name]
        ]
        self.assertEqual(len(partition_ids), 1154)
        self.assertEqual(len(partition_ids), len(set(partition_ids)))
        self.assertCountEqual(partition_ids, canonical_ids)

        canonical_annotation_ids = [
            annotation_id
            for row in self.canonical_train
            for annotation_id in json.loads(row["source_annotation_ids"])
        ]
        partition_annotation_ids = [
            annotation_id
            for name in LABELED_SPLITS
            for row in self.manifests[name]
            for annotation_id in json.loads(row["source_annotation_ids"])
        ]
        source_annotation_ids = [str(row["id"]) for row in self.coco["annotations"]]
        self.assertEqual(len(partition_annotation_ids), 8199)
        self.assertCountEqual(partition_annotation_ids, canonical_annotation_ids)
        self.assertCountEqual(partition_annotation_ids, source_annotation_ids)

    def test_no_group_physical_image_hash_or_development_temporal_overlap(self) -> None:
        for field in ("group_id", "physical_image_id", "image_sha256"):
            sets = {
                name: {row[field] for row in self.manifests[name]}
                for name in ALL_SPLITS
            }
            for first, second in combinations(ALL_SPLITS, 2):
                self.assertFalse(
                    sets[first] & sets[second],
                    f"{field} crosses {first} and {second}",
                )

        train_clusters = {
            row["temporal_cluster_60s_id"]
            for row in self.manifests["development_train"]
        }
        validation_clusters = {
            row["temporal_cluster_60s_id"]
            for row in self.manifests["validation"]
        }
        self.assertFalse(train_clusters & validation_clusters)

        by_group: dict[str, set[str]] = defaultdict(set)
        by_physical: dict[str, set[str]] = defaultdict(set)
        for name in ALL_SPLITS:
            for row in self.manifests[name]:
                by_group[row["group_id"]].add(name)
                by_physical[row["physical_image_id"]].add(name)
        self.assertTrue(all(len(values) == 1 for values in by_group.values()))
        self.assertTrue(all(len(values) == 1 for values in by_physical.values()))

    def test_official_test_is_isolated_and_test_connected_train_is_quarantined(self) -> None:
        official_ids = {row["record_id"] for row in self.manifests["official_test"]}
        self.assertEqual(
            official_ids, {row["record_id"] for row in self.canonical_test}
        )
        self.assertEqual(
            {row["split"] for row in self.manifests["official_test"]},
            {"official_test"},
        )
        for name in ("development_train", "validation"):
            rows = self.manifests[name]
            self.assertTrue(all(row["dataset_partition"] == "train" for row in rows))
            self.assertTrue(
                all(not row["is_temporally_connected_to_test"] for row in rows)
            )
        self.assertTrue(
            all(
                row["is_temporally_connected_to_test"]
                for row in self.manifests["quarantine_test_temporal"]
            )
        )

    def test_seed_policy_and_record_order_are_stable_and_explicit(self) -> None:
        self.assertEqual({row["deterministic_assignment_seed"] for row in self.assignments}, {2026})
        self.assertEqual(len({row["split_policy_version"] for row in self.assignments}), 1)
        self.assertEqual(
            self.summary["selection"]["validation_cluster_assignment_sha256"],
            "5dc2a4481ce3c58c7bfb5114842ed9146588189638ac4ac1c6e4abe75bfdc2d8",
        )

        split_rank = {
            "development_train": 0,
            "validation": 1,
            "quarantine_test_temporal": 2,
            "official_test": 3,
        }
        assignment_keys = [
            (
                split_rank[row["split"]],
                row["group_id"],
                row["physical_image_id"],
            )
            for row in self.assignments
        ]
        self.assertEqual(assignment_keys, sorted(assignment_keys))

        assignment_for_group = {
            row["group_id"]: row["split"] for row in self.assignments
        }
        for name in ALL_SPLITS:
            expected_ids = [
                row["record_id"]
                for row in self.canonical_rows
                if assignment_for_group[row["group_id"]] == name
            ]
            actual_ids = [row["record_id"] for row in self.manifests[name]]
            self.assertEqual(actual_ids, expected_ids)

    def test_csv_and_parquet_values_schema_meaning_and_order_are_identical(self) -> None:
        artifacts = {
            "group_assignments": (split.GROUP_ASSIGNMENT_COLUMNS, self.assignments),
            **{
                f"{name}_manifest": (split.RECORD_MANIFEST_COLUMNS, self.manifests[name])
                for name in ALL_SPLITS
            },
        }
        for stem, (columns, parquet_rows) in artifacts.items():
            with self.subTest(stem=stem):
                header, csv_rows = _read_csv(SPLIT_DIR / f"{stem}.csv")
                table = pq.read_table(SPLIT_DIR / f"{stem}.parquet")
                self.assertEqual(header, list(columns))
                self.assertEqual(table.column_names, list(columns))
                self.assertEqual(
                    csv_rows,
                    [
                        {
                            column: canonical._csv_value(row[column])
                            for column in columns
                        }
                        for row in parquet_rows
                    ],
                )

    def test_published_checksums_schema_and_summary_are_self_consistent(self) -> None:
        self.assertEqual(self.checksums["hash_algorithm"], "sha256")
        self.assertFalse(self.checksums["self_checksum_included"])
        self.assertEqual(
            set(self.checksums["outputs"]),
            EXPECTED_OUTPUTS - {"split_checksums.json"},
        )
        for name, expected in self.checksums["outputs"].items():
            self.assertEqual(_sha256(SPLIT_DIR / name), expected)
        self.assertEqual(
            self.schema["group_assignments"]["column_order"],
            list(split.GROUP_ASSIGNMENT_COLUMNS),
        )
        self.assertEqual(
            self.schema["record_manifests"]["column_order"],
            list(split.RECORD_MANIFEST_COLUMNS),
        )

        manifest_counts = {
            name: len(rows) for name, rows in self.manifests.items()
        }
        assignment_counts = Counter(row["split"] for row in self.assignments)
        self.assertEqual(
            self.summary["counts"]["physical_observations_by_split"],
            dict(sorted(assignment_counts.items())),
        )
        self.assertEqual(
            self.summary["counts"]["manifest_records_by_split"],
            manifest_counts,
        )

    def test_distribution_summary_matches_recomputation_from_group_assignments(self) -> None:
        expected = split.distribution_balance_summary(self.assignments)
        self.assertEqual(self.summary["distribution_balance"], expected)
        for split_name in LABELED_SPLITS:
            group_rows = [
                row for row in self.assignments if row["split"] == split_name
            ]
            reported = self.summary["distribution_balance"][split_name]
            self.assertEqual(
                reported["site_suffix_counts"],
                dict(sorted(Counter(row["site_suffix"] for row in group_rows).items())),
            )
            self.assertEqual(
                reported["capture_year_counts"],
                {
                    str(key): value
                    for key, value in sorted(
                        Counter(row["capture_year"] for row in group_rows).items()
                    )
                },
            )
            self.assertEqual(
                reported["annotation_variant_count_counts"],
                {
                    str(key): value
                    for key, value in sorted(
                        Counter(
                            row["annotation_variant_count"] for row in group_rows
                        ).items()
                    )
                },
            )

        independent_instance_counts = {
            name: sum(int(row["instance_count"] or 0) for row in rows)
            for name, rows in self.manifests.items()
        }
        self.assertEqual(
            self.summary["counts"]["annotation_instances_by_split"],
            independent_instance_counts,
        )
        self.assertEqual(sum(independent_instance_counts.values()), 8199)
        independent_category_counts = {
            name: {
                str(category_id): sum(
                    int(row[f"category_{category_id}_count"] or 0)
                    for row in rows
                )
                for category_id in range(1, 5)
            }
            for name, rows in self.manifests.items()
        }
        self.assertEqual(
            self.summary["counts"]["category_instances_by_split"],
            independent_category_counts,
        )
        labeled_clusters = {
            row["temporal_cluster_60s_id"]
            for row in self.assignments
            if row["dataset_partition"] == "train"
        }
        self.assertEqual(
            self.summary["counts"]["labeled_temporal_clusters"],
            len(labeled_clusters),
        )

    def test_rebuild_is_byte_identical_and_raw_and_canonical_evidence_are_immutable(self) -> None:
        before_outputs = {
            name: _sha256(SPLIT_DIR / name) for name in EXPECTED_OUTPUTS
        }
        before_canonical = {
            path.name: _sha256(path)
            for path in CANONICAL_DIR.iterdir()
            if path.is_file() and path.name != ".gitkeep"
        }
        raw_before = canonical.snapshot_tree(RAW_ROOT)
        self.assertEqual(canonical.snapshot_digest(raw_before), EXPECTED_RAW_SHA256)

        result = split.build_grouped_split(self.config)
        self.assertTrue(result.passed_phase2_gate)

        after_outputs = {
            name: _sha256(SPLIT_DIR / name) for name in EXPECTED_OUTPUTS
        }
        after_canonical = {
            path.name: _sha256(path)
            for path in CANONICAL_DIR.iterdir()
            if path.is_file() and path.name != ".gitkeep"
        }
        self.assertEqual(after_outputs, before_outputs)
        self.assertEqual(after_canonical, before_canonical)
        self.assertEqual(canonical.snapshot_tree(RAW_ROOT), raw_before)

    def test_experiment_registry_and_phase3_boundary_remain_untouched(self) -> None:
        _, rows = _read_csv(REGISTRY_PATH)
        self.assertEqual(
            [row["experiment_id"] for row in rows],
            ["yolo26s_baseline", "mask2former_baseline"],
        )
        self.assertTrue(all(row["status"] == "planned" for row in rows))
        self.assertTrue(all(int(row["completed_full_runs"]) == 0 for row in rows))

        for path in (
            PROJECT_ROOT / "data_processed" / "yolo26",
            PROJECT_ROOT / "data_processed" / "mask2former",
            PROJECT_ROOT / "experiments" / "yolo26s_baseline",
            PROJECT_ROOT / "experiments" / "mask2former_baseline",
        ):
            if path.exists():
                self.assertEqual(
                    [item for item in path.rglob("*") if item.is_file() and item.name != ".gitkeep"],
                    [],
                    f"Post-Phase-2 artifact found under {path}",
                )

        prohibited_suffixes = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}
        prohibited_names = {
            "predictions",
            "checkpoints",
            "weights",
            "runs",
            "submissions",
        }
        for path in PROJECT_ROOT.rglob("*"):
            if ".git" in path.parts or "solar-env" in path.parts:
                continue
            self.assertNotIn(path.suffix.casefold(), prohibited_suffixes)
            if path.is_dir():
                self.assertNotIn(path.name.casefold(), prohibited_names)


if __name__ == "__main__":
    unittest.main()
