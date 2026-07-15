"""Integration contract for the immutable Phase 0 audit.

These tests intentionally exercise the downloaded dataset but never write below
the raw dataset root.  They also guard the boundary between Phase 0 and later
phases: no splits, converted labels, weights, predictions, or training artifacts
may appear while this suite is in force.
"""

from __future__ import annotations

import csv
import hashlib
import json
import tomllib
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "MAGFiLO_1.0_Kaggle_2026"
TRAIN_IMAGES = RAW_ROOT / "train" / "train_images"
TEST_IMAGES = RAW_ROOT / "test" / "test_images"
ANNOTATIONS = RAW_ROOT / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"

EXPECTED_ANNOTATION_SHA256 = (
    "5da9e92b5a1a1947fd5d57adb6688269625c48ec1ef884daf2a01618c9ed54a1"
)
EXPECTED_COMBINED_IMAGE_SHA256 = (
    "32032a7010920c1320058fe4491e73bf2d5a68a16320d5b49f30c9ba23ad26e3"
)
EXPECTED_REPRESENTATIVE_SELECTION_SHA256 = (
    "f71254ac851aa0df461b15e06e15061ba680c3490bc83f26870d4d8f3163d437"
)
EXPECTED_CROSS_TEMPORAL_PAIRS = {
    (
        "20130208063154Uh.jpeg",
        "20130208063134Lh.jpeg",
        20,
    ),
    (
        "20150913082014Th.jpeg",
        "20150913082034Lh.jpeg",
        20,
    ),
    (
        "20201228202430Ch.jpeg",
        "20201228202510Mh.jpeg",
        40,
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _combined_image_digest(paths: list[Path]) -> str:
    """Match the stable pre-implementation shell checksum manifest digest."""

    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(PROJECT_ROOT)
        line = f"{_sha256(path)}  {relative}\n".encode("utf-8")
        digest.update(line)
    return digest.hexdigest()


def _capture_time(path: Path) -> datetime:
    return datetime.strptime(path.stem[:14], "%Y%m%d%H%M%S")


class RawDatasetContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_paths = sorted(TRAIN_IMAGES.glob("*.jpeg"))
        cls.test_paths = sorted(TEST_IMAGES.glob("*.jpeg"))
        with ANNOTATIONS.open("r", encoding="utf-8") as handle:
            cls.coco = json.load(handle)

    def test_raw_counts_and_coco_schema(self) -> None:
        self.assertEqual(len(self.train_paths), 707)
        self.assertEqual(len(self.test_paths), 180)
        self.assertEqual(set(self.coco), {"info", "licenses", "categories", "images", "annotations"})
        self.assertEqual(len(self.coco["images"]), 1154)
        self.assertEqual(len(self.coco["annotations"]), 8199)

        category_counts = Counter(annotation["category_id"] for annotation in self.coco["annotations"])
        self.assertEqual(category_counts, Counter({1: 2535, 2: 2590, 3: 3074}))
        self.assertEqual([category["id"] for category in self.coco["categories"]], [1, 2, 3, 4])

    def test_json_filenames_match_physical_train_images(self) -> None:
        json_filenames = {image["file_name"] for image in self.coco["images"]}
        physical_filenames = {path.name for path in self.train_paths}
        self.assertEqual(json_filenames, physical_filenames)

    def test_annotation_record_multiplicity_is_preserved(self) -> None:
        multiplicity = Counter(image["file_name"] for image in self.coco["images"])
        self.assertEqual(len(multiplicity), 707)
        self.assertEqual(Counter(multiplicity.values()), Counter({1: 411, 2: 145, 3: 151}))
        self.assertEqual(sum(count - 1 for count in multiplicity.values()), 447)

    def test_all_images_fully_decode_at_expected_shape_and_mode(self) -> None:
        for path in self.train_paths + self.test_paths:
            with self.subTest(path=path.name), Image.open(path) as image:
                image.load()
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(image.mode, "L")
                self.assertEqual(image.size, (2048, 2048))

    def test_raw_content_matches_preimplementation_digest(self) -> None:
        self.assertEqual(_sha256(ANNOTATIONS), EXPECTED_ANNOTATION_SHA256)
        self.assertEqual(
            _combined_image_digest(self.train_paths + self.test_paths),
            EXPECTED_COMBINED_IMAGE_SHA256,
        )

    def test_exact_temporal_pairs_are_recorded_not_excluded(self) -> None:
        cross_pairs: set[tuple[str, str, int]] = set()
        for train_path in self.train_paths:
            train_time = _capture_time(train_path)
            for test_path in self.test_paths:
                difference = int(abs((train_time - _capture_time(test_path)).total_seconds()))
                if difference <= 60:
                    cross_pairs.add((train_path.name, test_path.name, difference))
        self.assertEqual(cross_pairs, EXPECTED_CROSS_TEMPORAL_PAIRS)

        within_train = 0
        for index, left in enumerate(self.train_paths):
            left_time = _capture_time(left)
            for right in self.train_paths[index + 1 :]:
                if abs((left_time - _capture_time(right)).total_seconds()) <= 60:
                    within_train += 1
        self.assertEqual(within_train, 9)


class PhaseBoundaryTests(unittest.TestCase):
    def test_phase0_config_freezes_test_content_and_temporal_policy(self) -> None:
        with (PROJECT_ROOT / "configs" / "phase0.toml").open("rb") as handle:
            config = tomllib.load(handle)
        self.assertTrue(config["audit"]["verify_test_decode"])
        self.assertFalse(config["audit"]["allow_test_visual_analysis"])
        self.assertEqual(config["audit"]["temporal_window_seconds"], 60)
        self.assertEqual(config["audit"]["representative_count"], 24)
        self.assertTrue(config["audit"]["preserve_annotation_variants"])

    def test_registry_has_exactly_two_planned_unrun_experiments(self) -> None:
        with (PROJECT_ROOT / "EXPERIMENT_REGISTRY.csv").open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(
            {row["experiment_id"] for row in rows},
            {"yolo26s_baseline", "mask2former_baseline"},
        )
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["status"], "planned")
            self.assertEqual(row["authorized_full_runs"], "1")
            self.assertEqual(row["completed_full_runs"], "0")

    def test_no_phase1_or_training_artifacts_exist(self) -> None:
        for directory in (
            PROJECT_ROOT / "splits",
            PROJECT_ROOT / "data_processed" / "canonical",
            PROJECT_ROOT / "data_processed" / "yolo26",
            PROJECT_ROOT / "data_processed" / "mask2former",
            PROJECT_ROOT / "experiments" / "yolo26s_baseline",
            PROJECT_ROOT / "experiments" / "mask2former_baseline",
        ):
            unexpected = [path for path in directory.rglob("*") if path.is_file() and path.name != ".gitkeep"]
            self.assertEqual(unexpected, [], msg=f"Unexpected Phase 1/training artifacts: {unexpected}")

        prohibited_suffixes = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}
        prohibited: list[Path] = []
        for top_level in ("src", "scripts", "configs", "reports", "experiments", "data_processed"):
            root = PROJECT_ROOT / top_level
            if root.exists():
                prohibited.extend(
                    path for path in root.rglob("*") if path.is_file() and path.suffix in prohibited_suffixes
                )
        self.assertEqual(prohibited, [])

    def test_mandatory_phase0_evidence_exists_after_audit(self) -> None:
        mandatory = (
            PROJECT_ROOT / "reports" / "DATASET_AUDIT.md",
            PROJECT_ROOT / "reports" / "DATASET_SCHEMA.md",
            PROJECT_ROOT / "reports" / "LEAKAGE_AUDIT.md",
            PROJECT_ROOT / "reports" / "data_audit" / "summary.json",
            PROJECT_ROOT / "reports" / "data_audit" / "image_checksums.csv",
            PROJECT_ROOT / "reports" / "data_audit" / "annotation_issues.csv",
            PROJECT_ROOT / "reports" / "data_audit" / "annotation_agreement.csv",
            PROJECT_ROOT / "reports" / "data_audit" / "observation_groups.csv",
            PROJECT_ROOT / "reports" / "data_audit" / "temporal_pairs.csv",
            PROJECT_ROOT / "reports" / "data_audit" / "environment.json",
        )
        missing = [path for path in mandatory if not path.is_file()]
        self.assertEqual(missing, [], msg=f"Missing Phase 0 evidence: {missing}")

    def test_generated_summary_records_integrity_without_starting_phase1(self) -> None:
        summary_path = PROJECT_ROOT / "reports" / "data_audit" / "summary.json"
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)

        self.assertEqual(summary["phase"], 0)
        self.assertTrue(summary["raw"]["unchanged"])
        self.assertEqual(summary["images"]["total"], 887)
        self.assertEqual(summary["images"]["decoded"], 887)
        self.assertEqual(summary["coco"]["image_records"], 1154)
        self.assertEqual(summary["coco"]["observation_groups"], 707)
        self.assertEqual(summary["coco"]["annotations"], 8199)
        self.assertEqual(summary["images"]["format_counts"]["all"], {"JPEG": 887})
        self.assertEqual(summary["images"]["mode_counts"]["all"], {"L": 887})
        self.assertEqual(summary["images"]["dimension_counts"]["all"], {"2048x2048": 887})
        self.assertEqual(summary["images"]["corrupt_or_undecodable"], 0)
        for subset in ("all", "train", "test"):
            self.assertEqual(
                summary["images"]["exact_duplicate_hashes"][subset],
                {
                    "duplicate_hash_groups": 0,
                    "files_in_duplicate_hash_groups": 0,
                    "duplicate_excess_files": 0,
                },
            )
        self.assertEqual(summary["coco"]["categories_declared"], 4)
        self.assertEqual(summary["coco"]["categories_populated"], 3)
        self.assertEqual(
            summary["coco"]["annotation_record_multiplicity"],
            {"1": 411, "2": 145, "3": 151},
        )
        self.assertEqual(summary["coco"]["objects_per_image_record"]["count"], 1154)
        self.assertEqual(summary["coco"]["empty_image_records"], 0)
        self.assertEqual(summary["coco"]["empty_physical_observations"], 0)
        self.assertEqual(summary["stored_instance_geometry"]["foreground_area_pixels"]["count"], 8199)
        self.assertEqual(summary["stored_instance_geometry"]["bbox_width_pixels"]["count"], 8199)
        self.assertEqual(summary["stored_instance_geometry"]["bbox_height_pixels"]["count"], 8199)
        self.assertEqual(summary["stored_instance_geometry"]["bbox_area_pixels"]["count"], 8199)
        self.assertEqual(summary["per_record_foreground"]["union_pixels"]["count"], 1154)
        fractions = summary["per_record_foreground"]["fraction_of_image"]
        self.assertEqual(fractions["count"], 1154)
        self.assertGreaterEqual(fractions["min"], 0.0)
        self.assertLessEqual(fractions["max"], 1.0)
        self.assertEqual(
            summary["missing_references"],
            {
                "train_images_without_coco_record": 0,
                "coco_filenames_without_physical_train_image": 0,
                "annotations_without_image_record": 0,
            },
        )
        self.assertEqual(
            summary["temporal_pairs"],
            {"cross_train_test": 3, "within_test": 1, "within_train": 9},
        )
        self.assertTrue(summary["phase_gate"]["dataset_integrity_passed"])
        self.assertEqual(summary["phase_gate"]["fatal_issue_count"], 0)
        self.assertFalse(summary["phase_gate"]["phase1_started"])

    def test_temporal_evidence_keeps_the_three_cross_pairs(self) -> None:
        path = PROJECT_ROOT / "reports" / "data_audit" / "temporal_pairs.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        cross_pairs = {
            (row["file_name_a"], row["file_name_b"], int(row["delta_seconds"]))
            for row in rows
            if row["relation"] == "cross_train_test"
        }
        self.assertEqual(cross_pairs, EXPECTED_CROSS_TEMPORAL_PAIRS)

    def test_representative_overlays_are_train_only(self) -> None:
        path = PROJECT_ROOT / "reports" / "data_audit" / "representative_selection.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        train_names = {path.name for path in TRAIN_IMAGES.glob("*.jpeg")}
        test_names = {path.name for path in TEST_IMAGES.glob("*.jpeg")}
        self.assertGreaterEqual(len(rows), 20)
        self.assertEqual(len(rows), 24)
        self.assertEqual(_sha256(path), EXPECTED_REPRESENTATIVE_SELECTION_SHA256)
        for row in rows:
            self.assertIn(row["file_name"], train_names)
            self.assertNotIn(row["file_name"], test_names)
            self.assertTrue((PROJECT_ROOT / row["overlay_path"]).is_file())

    def test_environment_evidence_scopes_cuda_result_to_execution_context(self) -> None:
        path = PROJECT_ROOT / "reports" / "data_audit" / "environment.json"
        with path.open("r", encoding="utf-8") as handle:
            environment = json.load(handle)
        self.assertEqual(environment["pytorch"]["status"], "imported")
        self.assertIsNotNone(environment["packages"]["focus"]["torch"])
        probe = environment["cuda_probe"]
        self.assertIn(probe["status"], {"passed", "context_unavailable"})
        if probe["status"] == "context_unavailable":
            self.assertEqual(probe["host_gpu_assessment"], "not_determined")
            self.assertIn("current execution context", probe["scope_note"])


if __name__ == "__main__":
    unittest.main()
