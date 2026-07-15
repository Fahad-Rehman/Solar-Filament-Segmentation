"""Focused unit and validation-failure tests for the Phase 1 manifest."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from filament_pipeline.data import canonical_manifest as manifest  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "configs" / "phase1.toml"
RAW_ANNOTATIONS = (
    PROJECT_ROOT
    / "MAGFiLO_1.0_Kaggle_2026"
    / "train"
    / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
)
CANONICAL_DIR = PROJECT_ROOT / "data_processed" / "canonical"


class ManifestIdentityAndConfigTests(unittest.TestCase):
    """Exercise stable identifiers, schema declarations, and phase boundaries."""

    def _assert_modified_config_rejected(self, old: str, new: str) -> None:
        template = CONFIG_PATH.read_text(encoding="utf-8")
        template = template.replace(
            'project_root = ".."', f'project_root = "{PROJECT_ROOT.as_posix()}"', 1
        )
        self.assertIn(old, template)
        template = template.replace(old, new, 1)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "phase1.toml"
            path.write_text(template, encoding="utf-8")
            with self.assertRaises((manifest.ManifestValidationError, FileNotFoundError)):
                manifest.load_manifest_config(path)

    def test_config_resolves_relative_paths_and_canonical_outputs(self) -> None:
        config = manifest.load_manifest_config(CONFIG_PATH)
        self.assertEqual(config.project_root, PROJECT_ROOT)
        self.assertEqual(
            config.raw_root, PROJECT_ROOT / "MAGFiLO_1.0_Kaggle_2026"
        )
        self.assertEqual(config.canonical_dir, CANONICAL_DIR)
        self.assertFalse(config.canonical_dir.is_relative_to(config.raw_root))
        self.assertEqual(config.train_split_value, "unassigned")
        self.assertEqual(config.test_split_value, "official_test")
        self.assertTrue(config.preserve_annotation_variants)
        self.assertFalse(config.allow_test_content_fields)
        self.assertTrue(config.verify_reproducible_build)
        self.assertEqual(config.temporal_window_seconds, 60)
        self.assertEqual(len(config.output_paths), 9)

    def test_config_rejects_relaxed_phase1_safeguards(self) -> None:
        changes = (
            ('hash_algorithm = "sha256"', 'hash_algorithm = "md5"'),
            ("preserve_annotation_variants = true", "preserve_annotation_variants = false"),
            ("allow_test_content_fields = false", "allow_test_content_fields = true"),
            ("verify_reproducible_build = true", "verify_reproducible_build = false"),
            ('train_split_value = "unassigned"', 'train_split_value = "train"'),
            ('test_split_value = "official_test"', 'test_split_value = "test"'),
            ("temporal_window_seconds = 60", "temporal_window_seconds = 61"),
        )
        for old, new in changes:
            with self.subTest(setting=old):
                self._assert_modified_config_rejected(old, new)

    def test_config_rejects_outputs_under_raw_root(self) -> None:
        self._assert_modified_config_rejected(
            'canonical_dir = "data_processed/canonical"',
            'canonical_dir = "MAGFiLO_1.0_Kaggle_2026/generated"',
        )

    def test_identifiers_are_namespaced_and_independent_of_row_order(self) -> None:
        file_name = "20130208063154Uh.jpeg"
        source_id = "010101-20130208063154Uh"
        self.assertEqual(manifest.normalize_filename(file_name), "20130208063154uh.jpeg")
        self.assertEqual(manifest.stable_group_id(file_name), "20130208063154uh")
        self.assertEqual(
            manifest.stable_physical_image_id(file_name), "physical:20130208063154uh"
        )
        self.assertEqual(
            manifest.stable_record_id("train", source_coco_image_id=source_id),
            f"train:{source_id}",
        )
        self.assertEqual(
            manifest.stable_record_id("test", original_filename=file_name),
            "official_test:20130208063154uh",
        )
        self.assertEqual(
            manifest.stable_annotation_set_id(source_id), f"annotation_set:{source_id}"
        )

    def test_identifier_helpers_reject_missing_or_unsupported_sources(self) -> None:
        with self.assertRaises(manifest.ManifestValidationError):
            manifest.stable_record_id("train")
        with self.assertRaises(manifest.ManifestValidationError):
            manifest.stable_record_id("test")
        with self.assertRaises(manifest.ManifestValidationError):
            manifest.stable_record_id("validation", original_filename="x.jpeg")
        with self.assertRaises(manifest.ManifestValidationError):
            manifest.stable_annotation_set_id("")

    def test_batch_extraction_requires_six_digits_and_matching_stem(self) -> None:
        file_name = "20130208063154Uh.jpeg"
        self.assertEqual(
            manifest.extract_annotation_batch_id(
                "010101-20130208063154Uh", file_name
            ),
            "010101",
        )
        for source_id in (
            "10101-20130208063154Uh",
            "ABCDEF-20130208063154Uh",
            "010101-20130208063134Lh",
            "01010120130208063154Uh",
        ):
            with self.subTest(source_id=source_id):
                self.assertIsNone(
                    manifest.extract_annotation_batch_id(source_id, file_name)
                )

    def test_timestamp_and_site_suffix_are_filename_metadata_only(self) -> None:
        value = manifest.parse_capture_timestamp("20201228202510Mh.jpeg")
        self.assertEqual(value, datetime(2020, 12, 28, 20, 25, 10))
        self.assertEqual(
            manifest.extract_source_site_suffix("20201228202510Mh.jpeg"), "Mh"
        )
        self.assertIsNone(manifest.parse_capture_timestamp("not-a-time.jpeg"))
        self.assertIsNone(manifest.extract_source_site_suffix("not-a-time.jpeg"))

    def test_schema_document_matches_the_explicit_typed_contract(self) -> None:
        config = manifest.load_manifest_config(CONFIG_PATH)
        document = manifest.manifest_schema_document(config)
        self.assertEqual(document["schema_version"], 1)
        self.assertEqual(tuple(document["column_order"]), manifest.MANIFEST_COLUMNS)
        self.assertEqual(len(document["fields"]), 39)
        self.assertEqual(
            document["test_forbidden_content_fields"],
            list(manifest.TEST_FORBIDDEN_CONTENT_FIELDS),
        )
        by_name = {field["name"]: field for field in document["fields"]}
        self.assertEqual(by_name["capture_timestamp"]["parquet_type"], "timestamp[us]")
        self.assertEqual(by_name["capture_date"]["parquet_type"], "date32[day]")
        self.assertEqual(by_name["source_record_index"]["parquet_type"], "int64")
        self.assertTrue(by_name["source_record_index"]["nullable"])
        self.assertFalse(by_name["record_id"]["nullable"])
        self.assertIn("stored source COCO", document["area_semantics"])

    def test_snapshot_digest_matches_phase0_serialization(self) -> None:
        snapshot = {
            "b.bin": {"size_bytes": 2, "sha256": "b" * 64},
            "a.bin": {"size_bytes": 1, "sha256": "a" * 64},
        }
        payload = (
            f"a.bin\0{1}\0{'a' * 64}\n"
            f"b.bin\0{2}\0{'b' * 64}\n"
        ).encode("utf-8")
        self.assertEqual(
            manifest.snapshot_digest(snapshot), hashlib.sha256(payload).hexdigest()
        )


class ManifestValidationFailureTests(unittest.TestCase):
    """Prove public validation fails closed for representative fatal violations."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = manifest.load_manifest_config(CONFIG_PATH)
        cls.evidence = manifest._load_phase0_evidence(cls.config)
        cls.image_records, annotations, _ = manifest._load_coco(cls.config)
        cls.source_annotation_ids = {str(row["id"]) for row in annotations}
        cls.train_rows = pq.read_table(CANONICAL_DIR / "train_manifest.parquet").to_pylist()
        cls.test_rows = pq.read_table(CANONICAL_DIR / "test_manifest.parquet").to_pylist()

    def _validate(
        self,
        train_rows: list[dict[str, object]] | None = None,
        test_rows: list[dict[str, object]] | None = None,
    ) -> None:
        manifest.validate_manifest_rows(
            self.config,
            self.evidence,
            self.train_rows if train_rows is None else train_rows,
            self.test_rows if test_rows is None else test_rows,
            self.image_records,
            self.source_annotation_ids,
        )

    def test_generated_rows_pass_the_public_validator(self) -> None:
        self._validate()

    def test_validator_rejects_source_record_or_annotation_loss(self) -> None:
        with self.assertRaisesRegex(
            manifest.ManifestValidationError, "Train manifest row count"
        ):
            self._validate(train_rows=list(self.train_rows[:-1]))

        changed = [dict(row) for row in self.train_rows]
        changed[0]["source_annotation_ids"] = "[]"
        with self.assertRaisesRegex(
            manifest.ManifestValidationError, "annotation relationships"
        ):
            self._validate(train_rows=changed)

    def test_validator_rejects_test_content_and_split_assignment(self) -> None:
        changed_test = [dict(row) for row in self.test_rows]
        changed_test[0]["instance_count"] = 0
        with self.assertRaisesRegex(
            manifest.ManifestValidationError, "forbidden fields"
        ):
            self._validate(test_rows=changed_test)

        changed_train = [dict(row) for row in self.train_rows]
        changed_train[0]["split"] = "train"
        with self.assertRaisesRegex(
            manifest.ManifestValidationError, "train/validation split"
        ):
            self._validate(train_rows=changed_train)

    def test_validator_rejects_overlap_and_group_inconsistency(self) -> None:
        changed_test = [dict(row) for row in self.test_rows]
        changed_test[0]["image_sha256"] = self.train_rows[0]["image_sha256"]
        with self.assertRaisesRegex(manifest.ManifestValidationError, "hashes overlap"):
            self._validate(test_rows=changed_test)

        changed_train = [dict(row) for row in self.train_rows]
        repeated_index = next(
            index
            for index, row in enumerate(changed_train)
            if int(row["annotation_variant_count"]) > 1
        )
        changed_train[repeated_index]["image_relative_path"] = "wrong/path.jpeg"
        with self.assertRaisesRegex(
            manifest.ManifestValidationError, "inconsistent image_relative_path"
        ):
            self._validate(train_rows=changed_train)

    def test_validator_rejects_disappearing_temporal_connection(self) -> None:
        changed_train = [dict(row) for row in self.train_rows]
        affected_index = next(
            index
            for index, row in enumerate(changed_train)
            if bool(row["is_temporally_connected_to_test"])
        )
        changed_train[affected_index]["is_temporally_connected_to_test"] = False
        with self.assertRaisesRegex(
            manifest.ManifestValidationError, "temporal connection flags"
        ):
            self._validate(train_rows=changed_train)

    def test_validator_rejects_schema_drift(self) -> None:
        changed_train = [dict(row) for row in self.train_rows]
        changed_train[0]["unexpected_field"] = "not allowed"
        with self.assertRaisesRegex(
            manifest.ManifestValidationError, "column order/schema"
        ):
            self._validate(train_rows=changed_train)


if __name__ == "__main__":
    unittest.main()
