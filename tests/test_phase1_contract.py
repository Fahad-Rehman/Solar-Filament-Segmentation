"""End-to-end contract tests for the completed Phase 1 gate."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import unittest
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from filament_pipeline.data import canonical_manifest as manifest  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "configs" / "phase1.toml"
RAW_ROOT = PROJECT_ROOT / "MAGFiLO_1.0_Kaggle_2026"
ANNOTATION_PATH = (
    RAW_ROOT / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
)
CANONICAL_DIR = PROJECT_ROOT / "data_processed" / "canonical"
REGISTRY_PATH = PROJECT_ROOT / "EXPERIMENT_REGISTRY.csv"

EXPECTED_OUTPUTS = {
    "train_manifest.csv",
    "train_manifest.parquet",
    "test_manifest.csv",
    "test_manifest.parquet",
    "canonical_manifest.csv",
    "canonical_manifest.parquet",
    "manifest_schema.json",
    "manifest_summary.json",
    "manifest_checksums.json",
}
EXPECTED_RAW_SHA256 = (
    "b59840e0866f6ba879562f9e02c6bdf9405923c1d9b484b994757130a4a41811"
)
EXPECTED_CROSS_PAIRS = {
    ("20130208063154Uh.jpeg", "20130208063134Lh.jpeg", 20),
    ("20150913082014Th.jpeg", "20150913082034Lh.jpeg", 20),
    ("20201228202430Ch.jpeg", "20201228202510Mh.jpeg", 40),
}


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


class Phase1ManifestContractTests(unittest.TestCase):
    """Verify published artifacts against source data and the phase boundary."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = manifest.load_manifest_config(CONFIG_PATH)
        with ANNOTATION_PATH.open("r", encoding="utf-8") as handle:
            cls.coco = json.load(handle)
        cls.train_rows = pq.read_table(
            CANONICAL_DIR / "train_manifest.parquet"
        ).to_pylist()
        cls.test_rows = pq.read_table(
            CANONICAL_DIR / "test_manifest.parquet"
        ).to_pylist()
        cls.combined_rows = pq.read_table(
            CANONICAL_DIR / "canonical_manifest.parquet"
        ).to_pylist()

    def test_exact_artifact_row_and_physical_group_counts(self) -> None:
        published = {
            path.name
            for path in CANONICAL_DIR.iterdir()
            if path.is_file() and path.name != ".gitkeep"
        }
        self.assertEqual(published, EXPECTED_OUTPUTS)
        self.assertEqual(len(self.train_rows), 1154)
        self.assertEqual(len(self.test_rows), 180)
        self.assertEqual(len(self.combined_rows), 1334)
        self.assertEqual(len({row["group_id"] for row in self.train_rows}), 707)
        self.assertEqual(len({row["group_id"] for row in self.test_rows}), 180)
        self.assertEqual(len({row["group_id"] for row in self.combined_rows}), 887)

    def test_all_source_records_annotation_sets_and_instances_are_preserved(self) -> None:
        source_images = self.coco["images"]
        source_ids = [str(row["id"]) for row in source_images]
        row_source_ids = [str(row["source_coco_image_id"]) for row in self.train_rows]
        self.assertCountEqual(row_source_ids, source_ids)
        self.assertEqual(len(row_source_ids), len(set(row_source_ids)))

        annotation_set_ids = [row["annotation_set_id"] for row in self.train_rows]
        self.assertEqual(len(annotation_set_ids), 1154)
        self.assertEqual(len(set(annotation_set_ids)), 1154)
        self.assertEqual(
            set(annotation_set_ids),
            {manifest.stable_annotation_set_id(source_id) for source_id in source_ids},
        )

        manifested_annotation_ids: list[str] = []
        for row in self.train_rows:
            manifested_annotation_ids.extend(json.loads(row["source_annotation_ids"]))
        source_annotation_ids = [str(row["id"]) for row in self.coco["annotations"]]
        self.assertEqual(len(manifested_annotation_ids), 8199)
        self.assertCountEqual(manifested_annotation_ids, source_annotation_ids)

    def test_record_group_and_annotation_identifiers_are_stable(self) -> None:
        source_index = {
            str(row["id"]): (index, row)
            for index, row in enumerate(self.coco["images"])
        }
        record_ids: list[str] = []
        for row in self.train_rows:
            source_id = row["source_coco_image_id"]
            index, source = source_index[source_id]
            self.assertEqual(row["source_record_index"], index)
            self.assertEqual(row["original_filename"], source["file_name"])
            self.assertEqual(
                row["record_id"],
                manifest.stable_record_id("train", source_coco_image_id=source_id),
            )
            self.assertEqual(
                row["group_id"], manifest.stable_group_id(row["original_filename"])
            )
            self.assertEqual(
                row["physical_image_id"],
                manifest.stable_physical_image_id(row["original_filename"]),
            )
            self.assertEqual(
                row["annotation_set_id"], manifest.stable_annotation_set_id(source_id)
            )
            self.assertEqual(
                row["annotation_batch_id"],
                manifest.extract_annotation_batch_id(
                    source_id, row["original_filename"]
                ),
            )
            record_ids.append(row["record_id"])

        for row in self.test_rows:
            self.assertEqual(
                row["record_id"],
                manifest.stable_record_id(
                    "test", original_filename=row["original_filename"]
                ),
            )
            self.assertEqual(
                row["group_id"], manifest.stable_group_id(row["original_filename"])
            )
            record_ids.append(row["record_id"])
        self.assertEqual(len(record_ids), len(set(record_ids)))

    def test_variant_multiplicity_and_group_metadata_are_consistent(self) -> None:
        groups: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in self.train_rows:
            groups[row["group_id"]].append(row)
        self.assertEqual(
            {count: sum(len(rows) == count for rows in groups.values()) for count in (1, 2, 3)},
            {1: 411, 2: 145, 3: 151},
        )
        constant_fields = (
            "physical_image_id",
            "original_filename",
            "normalized_filename",
            "image_relative_path",
            "image_sha256",
            "capture_timestamp",
            "capture_date",
            "source_site_suffix",
            "width",
            "height",
            "image_mode",
            "image_format",
            "temporal_cluster_60s_id",
        )
        for group_id, rows in groups.items():
            with self.subTest(group_id=group_id):
                for field in constant_fields:
                    self.assertEqual(len({row[field] for row in rows}), 1)
                expected_count = len(rows)
                self.assertTrue(
                    all(row["annotation_variant_count"] == expected_count for row in rows)
                )
                self.assertTrue(
                    all(
                        row["has_repeated_annotation_variants"]
                        == (expected_count > 1)
                        for row in rows
                    )
                )

    def test_train_test_non_overlap_and_metadata_only_test_policy(self) -> None:
        self.assertFalse(
            {row["original_filename"] for row in self.train_rows}
            & {row["original_filename"] for row in self.test_rows}
        )
        self.assertFalse(
            {row["image_sha256"] for row in self.train_rows}
            & {row["image_sha256"] for row in self.test_rows}
        )
        self.assertFalse(
            {row["capture_timestamp"] for row in self.train_rows}
            & {row["capture_timestamp"] for row in self.test_rows}
        )
        for row in self.test_rows:
            for field in manifest.TEST_FORBIDDEN_CONTENT_FIELDS:
                self.assertIsNone(row[field], f"{field} populated for {row['record_id']}")

    def test_temporal_pairs_and_cross_partition_flags_are_preserved(self) -> None:
        phase0_pairs = PROJECT_ROOT / "reports" / "data_audit" / "temporal_pairs.csv"
        _, rows = _read_csv(phase0_pairs)
        actual_pairs = {
            (row["file_name_a"], row["file_name_b"], int(row["delta_seconds"]))
            for row in rows
            if row["relation"] == "cross_train_test"
        }
        self.assertEqual(actual_pairs, EXPECTED_CROSS_PAIRS)
        affected_train = {
            row["original_filename"]
            for row in self.train_rows
            if row["is_temporally_connected_to_test"]
        }
        affected_test = {
            row["original_filename"]
            for row in self.test_rows
            if row["is_temporally_connected_to_test"]
        }
        self.assertEqual(affected_train, {pair[0] for pair in EXPECTED_CROSS_PAIRS})
        self.assertEqual(affected_test, {pair[1] for pair in EXPECTED_CROSS_PAIRS})
        by_name = {
            row["original_filename"]: row["temporal_cluster_60s_id"]
            for row in self.combined_rows
        }
        for train_name, test_name, _ in EXPECTED_CROSS_PAIRS:
            self.assertEqual(by_name[train_name], by_name[test_name])

    def test_phase1_assigns_no_train_or_validation_split(self) -> None:
        self.assertEqual({row["split"] for row in self.train_rows}, {"unassigned"})
        self.assertEqual({row["split"] for row in self.test_rows}, {"official_test"})
        self.assertFalse(
            {str(row["split"]).casefold() for row in self.combined_rows}
            & {"train", "training", "validation", "valid", "val"}
        )

    def test_csv_parquet_schema_values_and_row_order_are_identical(self) -> None:
        for stem, parquet_rows in (
            ("train_manifest", self.train_rows),
            ("test_manifest", self.test_rows),
            ("canonical_manifest", self.combined_rows),
        ):
            with self.subTest(stem=stem):
                header, csv_rows = _read_csv(CANONICAL_DIR / f"{stem}.csv")
                table = pq.read_table(CANONICAL_DIR / f"{stem}.parquet")
                self.assertEqual(header, list(manifest.MANIFEST_COLUMNS))
                self.assertEqual(table.column_names, list(manifest.MANIFEST_COLUMNS))
                self.assertEqual(
                    csv_rows,
                    [
                        {
                            column: manifest._csv_value(row[column])
                            for column in manifest.MANIFEST_COLUMNS
                        }
                        for row in parquet_rows
                    ],
                )

        train_keys = [
            (
                row["group_id"],
                row["annotation_batch_id"] or "",
                row["source_coco_image_id"],
                row["record_id"],
            )
            for row in self.train_rows
        ]
        test_keys = [(row["group_id"], row["record_id"]) for row in self.test_rows]
        self.assertEqual(train_keys, sorted(train_keys))
        self.assertEqual(test_keys, sorted(test_keys))
        self.assertEqual(self.combined_rows, self.train_rows + self.test_rows)

    def test_published_checksums_and_summary_are_self_consistent(self) -> None:
        with (CANONICAL_DIR / "manifest_checksums.json").open(
            "r", encoding="utf-8"
        ) as handle:
            checksums = json.load(handle)
        with (CANONICAL_DIR / "manifest_summary.json").open(
            "r", encoding="utf-8"
        ) as handle:
            summary = json.load(handle)
        self.assertEqual(checksums["hash_algorithm"], "sha256")
        self.assertFalse(checksums["self_checksum_included"])
        self.assertEqual(set(checksums["outputs"]), EXPECTED_OUTPUTS - {"manifest_checksums.json"})
        for name, expected in checksums["outputs"].items():
            self.assertEqual(_sha256(CANONICAL_DIR / name), expected)
        self.assertEqual(checksums["inputs"]["raw_snapshot"], EXPECTED_RAW_SHA256)
        self.assertTrue(summary["raw"]["unchanged"])
        self.assertTrue(summary["validation"]["deterministic_twin_build_verified"])
        self.assertTrue(summary["phase_gate"]["canonical_manifest_passed"])
        self.assertFalse(summary["phase_gate"]["phase2_started"])

    def test_rebuild_is_byte_identical_and_raw_data_remains_immutable(self) -> None:
        before_outputs = {
            name: _sha256(CANONICAL_DIR / name) for name in EXPECTED_OUTPUTS
        }
        raw_before = manifest.snapshot_tree(RAW_ROOT)
        self.assertEqual(manifest.snapshot_digest(raw_before), EXPECTED_RAW_SHA256)
        result = manifest.build_canonical_manifest(self.config)
        self.assertTrue(result.passed_phase1_gate)
        after_outputs = {
            name: _sha256(CANONICAL_DIR / name) for name in EXPECTED_OUTPUTS
        }
        self.assertEqual(after_outputs, before_outputs)
        raw_after = manifest.snapshot_tree(RAW_ROOT)
        self.assertEqual(raw_after, raw_before)

    def test_no_phase2_conversion_model_inference_or_training_artifacts(self) -> None:
        for path in (
            PROJECT_ROOT / "splits",
            PROJECT_ROOT / "data_processed" / "yolo26",
            PROJECT_ROOT / "data_processed" / "mask2former",
            PROJECT_ROOT / "experiments" / "yolo26s_baseline",
            PROJECT_ROOT / "experiments" / "mask2former_baseline",
        ):
            if path.exists():
                self.assertEqual(
                    [item for item in path.rglob("*") if item.is_file() and item.name != ".gitkeep"],
                    [],
                    f"Phase 2 artifact found under {path}",
                )

        prohibited_suffixes = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}
        prohibited_names = {"predictions", "checkpoints", "weights", "runs", "submissions"}
        for path in PROJECT_ROOT.rglob("*"):
            if ".git" in path.parts or "solar-env" in path.parts:
                continue
            self.assertNotIn(path.suffix.casefold(), prohibited_suffixes)
            if path.is_dir():
                self.assertNotIn(path.name.casefold(), prohibited_names)

    def test_experiment_registry_still_has_two_planned_zero_completed_runs(self) -> None:
        _, rows = _read_csv(REGISTRY_PATH)
        self.assertEqual(
            [row["experiment_id"] for row in rows],
            ["yolo26s_baseline", "mask2former_baseline"],
        )
        self.assertTrue(all(row["status"] == "planned" for row in rows))
        self.assertTrue(all(int(row["authorized_full_runs"]) == 1 for row in rows))
        self.assertTrue(all(int(row["completed_full_runs"]) == 0 for row in rows))


if __name__ == "__main__":
    unittest.main()
