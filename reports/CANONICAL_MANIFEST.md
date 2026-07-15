# Canonical Manifest

## Purpose and phase boundary

Phase 1 creates a deterministic, typed index of the immutable source dataset. It preserves every source train record and every independent annotation variant while supplying a stable physical-observation identity for later leakage-safe splitting.

This phase does **not** create train/validation splits, select or reconcile annotations, convert labels, inspect test-image content, download model weights, run inference, or train a model. All train rows retain `split=unassigned`; official-test rows retain `split=official_test`.

## Row granularity

- `train_manifest`: one row per source COCO `images` record. There are 1,154 rows for 707 physical JPEGs.
- `test_manifest`: one metadata-only row per official-test JPEG. There are 180 rows.
- `canonical_manifest`: the train rows followed by the test rows. There are 1,334 rows for 887 physical observations.

The train manifest deliberately repeats physical-image metadata for independent annotation variants. It never collapses the 1,154 source records to 707 JPEG rows.

## Stable identifiers

| Field | Definition |
|---|---|
| `record_id` | `train:<source_coco_image_id>` for train, or `official_test:<normalized_stem>` for test. It is globally unique and does not depend on row order. |
| `source_coco_image_id` | Original COCO `images.id`, preserved exactly for train and null for test. |
| `source_record_index` | Zero-based position in the source COCO `images` array, retained for traceability and null for test. It is not used as an identity. |
| `physical_image_id` | `physical:<normalized_stem>`. All records backed by one JPEG share it. |
| `group_id` | NFC-normalized and case-folded physical filename stem. This is the required atomic grouping key for Phase 2. |
| `annotation_set_id` | `annotation_set:<source_coco_image_id>`, unique for every independent source variant and null for test. |
| `annotation_batch_id` | Six-digit prefix extracted only when the COCO image ID has the supported `<six digits>-<exact filename stem>` structure. It is a batch label, not an inferred annotator identity. |

Identity is filename-based, not perceptual. If a future source snapshot contains the same SHA-256 under different filenames, the build reports that fact but does not merge the observations.

## Annotation-variant preservation

All 1,154 train COCO image records map one-to-one to manifest rows and one-to-one to `annotation_set_id` values. The manifest also preserves each row's sorted source annotation IDs, instance count, four category counts, polygon count, vertex count, and source-stored area aggregates. It does not merge, average, union, choose, repair, rasterize, or form consensus annotations.

The 707 train groups have this source multiplicity:

| Annotation records per physical observation | Physical observations | Manifest rows |
|---:|---:|---:|
| 1 | 411 | 411 |
| 2 | 145 | 290 |
| 3 | 151 | 453 |
| **Total** | **707** | **1,154** |

Thus 296 physical observations and 743 train rows are part of repeated-annotation groups.

## Grouping policy

Rows sharing a `group_id` must agree on original filename, normalized filename, image path, SHA-256, width, height, capture timestamp/date, site suffix, image mode/format, physical image ID, and 60-second temporal-cluster ID. The builder validates this against Phase 0 evidence and fails closed on disagreement.

`source_site_suffix` records the supported suffix after the fourteen-digit timestamp (for example, `Ch` or `Uh`). It is not promoted to an authoritative observatory identity because no authoritative local mapping establishes that interpretation.

## Temporal metadata policy

`temporal_cluster_60s_id` preserves the deterministic connected-component labels from Phase 0. Across all 887 physical observations there are 874 clusters: 861 singleton clusters and 13 two-member clusters.

The three known train/test near-simultaneous pairs remain present and flagged on both sides:

| Cluster | Train filename | Test filename | Absolute delta |
|---|---|---|---:|
| `TC-0051` | `20130208063154Uh.jpeg` | `20130208063134Lh.jpeg` | 20 s |
| `TC-0101` | `20150913082014Th.jpeg` | `20150913082034Lh.jpeg` | 20 s |
| `TC-0158` | `20201228202430Ch.jpeg` | `20201228202510Mh.jpeg` | 40 s |

Exactly three train physical observations and three test physical observations have `is_temporally_connected_to_test=true`. No file has been removed, moved, excluded, or quarantined. Phase 2 must decide the exclusion/quarantine policy when creating grouped splits.

## Official-test restrictions

Test rows contain integrity and metadata only: deterministic IDs, filename/path, SHA-256, capture timestamp/date, site suffix, dimensions, image mode/format, temporal-cluster metadata, partition, and split label. All source-annotation IDs, annotation-set/batch fields, counts, polygon/area aggregates, and variant fields are null.

Phase 1 does not create test masks, visualizations, intensity statistics, preprocessing comparisons, or model-related analysis, and it does not perform subjective test-image inspection. Image properties in the manifest are carried forward from the Phase 0 integrity evidence.

## Schema and ordering

The explicit 39-column contract is:

```text
record_id, dataset_partition, source_coco_image_id, source_record_index,
physical_image_id, group_id, annotation_set_id, annotation_batch_id,
original_filename, normalized_filename, image_relative_path,
annotation_source_relative_path, source_annotation_ids, image_sha256,
capture_timestamp, capture_date, source_site_suffix, width, height,
image_mode, image_format, instance_count, populated_category_count,
category_1_count, category_2_count, category_3_count, category_4_count,
total_polygon_count, total_polygon_vertex_count,
total_foreground_area_from_annotations,
foreground_fraction_from_annotations, minimum_instance_area,
maximum_instance_area, median_instance_area,
has_repeated_annotation_variants, annotation_variant_count,
temporal_cluster_60s_id, is_temporally_connected_to_test, split
```

Parquet provides the typed downstream representation: strings, nullable/non-nullable integers and floats, booleans, `timestamp[us]`, and `date32[day]`. CSV provides an inspectable representation with the same column order and row values. The machine-readable nullability, type, semantics, and allowed-value contract is in `data_processed/canonical/manifest_schema.json`.

Rows are deterministic: train rows sort by group ID, annotation batch ID, source COCO image ID, and record ID; test rows sort by group ID and record ID; the combined manifest stores all train rows followed by all test rows.

## Counts and source aggregates

- 1,154 independent train annotation sets and 8,199 source instance annotations.
- Category totals: Left 2,535; Right 2,590; Unidentifiable 3,074; Ambiguous 0.
- 8,199 stored polygon rings with 648,290 vertices.
- Total source-stored annotation area: 17,380,527 pixels across annotation sets. Overlap between instances is not unioned, so this is not a raster-union area.
- No exact train/test filename, capture-timestamp, or SHA-256 overlap.
- No identical SHA-256 values occur under different filenames in this snapshot.

## Validation results

The builder verifies Phase 0 evidence counts and hashes, every COCO image/annotation relationship, group metadata consistency, annotation-variant preservation, allowed split labels, metadata-only test rows, train/test non-overlap, all three cross-set temporal pairs, explicit CSV/Parquet schema and row parity, and raw-data immutability.

Each invocation creates two independent staged artifact sets from identical inputs and requires byte-identical SHA-256 values before atomically publishing each output. The published manifest records raw snapshot SHA-256 `b59840e0866f6ba879562f9e02c6bdf9405923c1d9b484b994757130a4a41811`, matching Phase 0. `manifest_checksums.json` records the eight non-recursive output hashes plus input/evidence hashes; it intentionally excludes its own checksum to avoid recursion.

## Remaining uncertainties

- The official evaluator, submission encoding, matching/tie-breaking behavior, and sample submission are not available locally.
- Organizer policy for using independent annotation variants is unresolved; Phase 1 therefore preserves all variants without choosing among them.
- Phase 2 must define the policy for train observations connected to official test within 60 seconds.
- The filename site suffix has no locally available authoritative observatory-name mapping.
- Model/backbone details remain outside this data-manifest phase. Both authorized experiments remain planned with zero completed runs.

## Phase 2 consumption contract

When explicitly authorized, Phase 2 should read the typed Parquet manifest, operate on unique train `group_id` values, and assign every row for a group to the same split. It must resolve and document the three near-test temporal groups before split assignment. It must preserve `record_id`, `annotation_set_id`, and source annotation relationships so later conversions remain traceable and variant-aware. Official-test rows are not candidates for train/validation assignment.

No Phase 2 work has started.
