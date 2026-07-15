# Phase 2 Leakage-Safe Development Split Audit

## Purpose and status

This repository needs an internal validation holdout for checkpoint selection, overfitting detection, later threshold selection, and a fair comparison between the authorized YOLO26 and Mask2Former development experiments. Kaggle does not provide or require this internal development split. It is a repository-local evaluation control, not an official Kaggle split.

Phase 2 creates exactly one frozen split with four assignments:

- `development_train`
- `validation`
- `quarantine_test_temporal`
- `official_test`

No annotation conversion, model installation, model weight, forward pass, inference, prediction, training run, threshold tuning, or submission was created. Phase 3 has not started.

## Leakage unit and physical-observation policy

The canonical manifest contains 1,154 labeled records for 707 physical train observations. Phase 2 never splits by COCO image ID, manifest row, source record index, annotation-set ID, or annotation-batch ID.

`group_id` is the physical-observation key. All rows sharing a `group_id`, `physical_image_id`, or image SHA-256 inherit one assignment. The higher-level assignment unit is `temporal_cluster_60s_id`, using the Phase 1 connected components from the existing inclusive 60-second policy. All nine eligible within-train near-simultaneous pairs therefore remain atomic.

No image-similarity or perceptual-hash clustering was introduced.

## Annotation-variant preservation policy

All independent source variants are retained. Continuous and count balance fields use the deterministic median across every variant for a physical observation. Chirality proportions sum category counts across all variants and divide by their combined instance total. This aggregation is used only for split balance; it does not select, merge, average, union, repair, or create consensus annotations.

The three labeled outputs partition all 1,154 records and all 8,199 source annotation relationships exactly once.

## Official-test isolation and temporal quarantine

All 180 official-test records remain `official_test` and are excluded from candidate construction and distribution scoring. Phase 2 uses no official-test intensity statistics, labels, qualitative content, leaderboard results, or model performance.

The three labeled physical observations whose Phase 1 temporal clusters touch official test are assigned `quarantine_test_temporal`:

| Group ID | Temporal cluster | Manifest records | Instances |
|---|---|---:|---:|
| `20130208063154uh` | `TC-0051` | 1 | 9 |
| `20150913082014th` | `TC-0101` | 1 | 5 |
| `20201228202430ch` | `TC-0158` | 1 | 4 |
| **Total** | **3 clusters** | **3** | **18** |

No raw file was moved, deleted, renamed, modified, or copied. Whether these observations may be used in a future final retraining stage remains deferred pending organizer clarification.

## Exact split counts

| Split | Physical observations | Manifest records | Annotation instances | Temporal clusters |
|---|---:|---:|---:|---:|
| `development_train` | 598 | 974 | 6,924 | 590 |
| `validation` | 106 | 177 | 1,257 | 105 |
| `quarantine_test_temporal` | 3 | 3 | 18 | 3 |
| `official_test` | 180 | 180 | 0 | 179 |

The 707 labeled physical observations occupy 698 temporal clusters. After quarantine, the 704 eligible observations occupy 695 assignment units: 686 singleton clusters and nine two-observation clusters. The combined train/test manifest contains 874 distinct temporal clusters. The three cross-set cluster IDs occur once in quarantine and once in official test, so per-split temporal counts are not additive to the combined unique count.

The validation fraction is `106 / 704 = 0.15056818181818182` (15.0568%), inside the configured 14%–16% range and exactly the nominal 106-group target.

## Deterministic candidate generation

The fixed base seed is `2026`. The builder generates 4,096 candidates by assigning each eligible temporal cluster a stable SHA-256 rank derived from the base seed, candidate index, and cluster ID. It greedily fills the validation target without breaking a cluster.

Candidates are ordered by:

1. Absolute distance from 106 validation physical observations.
2. Labeled-training-only distribution-balance score.
3. SHA-256 of the sorted validation-cluster assignment.
4. Candidate index.

The balance score sums total-variation drift for site suffix, calendar year, annotation-variant count, and quintile bins of median instance count, median foreground fraction, and median polygon vertex count, plus absolute drift in mean chirality-category proportions. No drift threshold is fatal; the statistics are reported transparently.

Selected candidate: index `2750`; validation assignment SHA-256: `5dc2a4481ce3c58c7bfb5114842ed9146588189638ac4ac1c6e4abe75bfdc2d8`; size error: `0`; balance score: `0.27393512183181895`.

## Site-suffix distribution

Site suffixes remain source codes; no observatory names are inferred.

| Suffix | Eligible | Development train | Validation | Quarantine |
|---|---:|---:|---:|---:|
| `Bh` | 118 | 101 | 17 | 0 |
| `Ch` | 124 | 100 | 24 | 1 |
| `Lh` | 127 | 112 | 15 | 0 |
| `Mh` | 125 | 107 | 18 | 0 |
| `Th` | 109 | 93 | 16 | 1 |
| `Uh` | 101 | 85 | 16 | 1 |

The largest validation-versus-eligible site-share drift is 0.050278730703259 (5.03 percentage points). It is reported, not hidden or treated as fatal.

## Capture-year distribution

| Year | Eligible | Development train | Validation | Quarantine |
|---:|---:|---:|---:|---:|
| 2011 | 86 | 75 | 11 | 0 |
| 2012 | 92 | 80 | 12 | 0 |
| 2013 | 100 | 83 | 17 | 1 |
| 2014 | 102 | 85 | 17 | 0 |
| 2015 | 85 | 74 | 11 | 1 |
| 2016 | 80 | 69 | 11 | 0 |
| 2017 | 71 | 59 | 12 | 0 |
| 2018 | 26 | 23 | 3 | 0 |
| 2019 | 14 | 11 | 3 | 0 |
| 2020 | 8 | 7 | 1 | 1 |
| 2021 | 28 | 22 | 6 | 0 |
| 2022 | 12 | 10 | 2 | 0 |

The largest calendar-year share drift is 0.01838550600343053 (1.84 percentage points).

## Annotation-variant distribution

| Variants per physical observation | Eligible | Development train | Validation | Quarantine |
|---:|---:|---:|---:|---:|
| 1 | 408 | 348 | 60 | 3 |
| 2 | 145 | 124 | 21 | 0 |
| 3 | 151 | 126 | 25 | 0 |

The largest variant-count share drift is 0.021360420240137235 (2.14 percentage points). These counts also imply 974 development records, 177 validation records, and three quarantine records.

## Instance, foreground, and polygon-complexity distributions

Each statistic below is computed over one row per labeled physical observation after taking the median across that observation's independent variants.

| Split/reference | Median-instance min / median / mean / max | Foreground-fraction min / median / mean / max | Polygon-vertex min / median / mean / max |
|---|---|---|---|
| Eligible | 1 / 7 / 7.3232 / 26 | 0.00008667 / 0.00307524 / 0.00352356 / 0.01505327 | 16 / 505 / 564.1420 / 2,183 |
| Development train | 1 / 7 / 7.2751 / 21 | 0.00008917 / 0.00309676 / 0.00353678 / 0.01505327 | 16 / 509.5 / 564.8495 / 2,183 |
| Validation | 1 / 7 / 7.5943 / 26 | 0.00008667 / 0.00298905 / 0.00344902 / 0.01100826 | 16.5 / 494.5 / 560.1509 / 2,032 |
| Quarantine | 4 / 5 / 6.0000 / 9 | 0.00051236 / 0.00085950 / 0.00314339 / 0.00805831 | 118 / 121 / 504.6667 / 1,275 |

## Chirality-category distribution

These are source instance counts across all retained manifest records, not consensus labels.

| Category | Development train | Validation | Quarantine | Eligible total |
|---|---:|---:|---:|---:|
| 1 — Left | 2,152 | 376 | 7 | 2,528 |
| 2 — Right | 2,199 | 389 | 2 | 2,588 |
| 3 — Unidentifiable | 2,573 | 492 | 9 | 3,065 |
| 4 — Ambiguous | 0 | 0 | 0 | 0 |

Category 4 is retained in the schema even though it is unpopulated, and its zero value does not influence candidate ranking.

## Leakage and immutability validation

The Phase 2 gate verifies:

- Phase 1 checksum-document identity and every listed canonical artifact checksum.
- 1,334 canonical rows, 1,154 labeled rows, 707 labeled groups, and 180 official-test rows.
- Exactly three quarantine groups and exactly 704 eligible groups.
- Complete, non-duplicated partition of all labeled records and all 8,199 source annotation relationships.
- No `group_id`, `physical_image_id`, or image SHA-256 crosses split assignments.
- No `temporal_cluster_60s_id` crosses `development_train` and `validation`.
- Official-test isolation and mandatory quarantine of test-connected train groups.
- Canonical-order preservation and exact CSV/Parquet schema, values, and row parity.
- Byte-identical independent staged builds.
- Raw snapshot and every canonical Phase 1 file unchanged.
- Absence of Phase 3, conversion, weight, checkpoint, prediction, inference, and training artifacts.

The complete Phase 0 + Phase 1 + Phase 2 suite passes all 90 tests, including deliberate leakage, quarantine escape, canonical-input redirection, derived-summary tampering, and alternate-policy mutations.

Raw snapshot SHA-256 remains `b59840e0866f6ba879562f9e02c6bdf9405923c1d9b484b994757130a4a41811`. The canonical checksum-document SHA-256 remains `c5244dac71d7dd62f98eacb8acb3536a59779a1c654c41cc512b6279170fc916`.

## Published checksums

`split_checksums.json` records the twelve non-recursive output hashes. Its own SHA-256 is shown separately.

| Artifact | SHA-256 |
|---|---|
| `development_train_manifest.csv` | `c6184011daedf7ca0d7538229ac8f69f841c20ec4c43d52c2878bfa9bfca7e39` |
| `development_train_manifest.parquet` | `9634133e11e34cc1f1fe69465be06fd7eee3a52f09ec21c6df53f7ff3740b783` |
| `group_assignments.csv` | `ebf56bb56182093a2a5b66e9bd3f680afdf936fba0fef7339fd19ea470fb1d72` |
| `group_assignments.parquet` | `0dd518496481c2294c640ff638d59155de4d8a400300cf9019f8088fd7e12c4b` |
| `official_test_manifest.csv` | `458a9a48c82c14dcd7061925d0bd700a14e8089ff9d77a2f5a7b4f73fb691df7` |
| `official_test_manifest.parquet` | `7f42b92dcf5ed77ad3a10d35650723ce8e744b64b1d83efd26c22d72651e1bb4` |
| `quarantine_test_temporal_manifest.csv` | `a97b5f6d4048664899fc5a5eb10dda735e5b11ee2c9fbf207015da127620d18e` |
| `quarantine_test_temporal_manifest.parquet` | `258dc45b00dfe2ce72d8a466f74de94920b8441269161d779502b8fe75000124` |
| `split_schema.json` | `63a331c489f94dcace04ec741899071edbe84e173ed7dd4b63babf789f4f448b` |
| `split_summary.json` | `0578230b5e4eb2c4f090f2fa59d6a386d59cdc2255f08472baa2eaa57462774e` |
| `validation_manifest.csv` | `d7ee3c9be054f7e146f41480cca51ea6c7660fd8f03445e39aa5ba291a7837f3` |
| `validation_manifest.parquet` | `9694983222b7fe03e10a66da1c65a01784d434f9c956f9012074055f04fc61d6` |
| `split_checksums.json` (self, intentionally not embedded) | `8a2391420cd4335039e8d02d63bd71e4ff9a4aaabf80e1a3734583e8d6002866` |

## Notebook-specific warning

The shared YOLO notebook randomly splits COCO image records. That logic can place independent annotation variants of the same physical JPEG into both training and validation, so it must not be reused. This repository instead splits by physical observation and then by the higher-level temporal cluster. Shared notebooks are implementation references, not sources of truth for leakage policy; any borrowed idea must be independently validated.

## Known limitations and deferred policy

- This is one frozen holdout, not cross-validation, and no alternate split versions are authorized.
- Distribution balance is a deterministic metadata heuristic; no model performance or official-test content influenced it.
- Site-code semantics are unknown beyond the source suffix strings.
- Independent variant policy from the organizer remains unknown; variants are preserved rather than reconciled.
- The 60-second temporal policy is the committed leakage rule, not proof that two images are identical.
- Official evaluator, submission encoding, matching thresholds, and tie-breaking rules remain unavailable locally.
- Final-retraining use of the three quarantined observations remains deferred pending organizer clarification.

## Reproduction command

```bash
cd '/home/fahad/projects/solar filament competition'
solar-env/bin/python -m pip install -r requirements/phase2.txt
solar-env/bin/python scripts/create_grouped_split.py --config configs/phase2.toml
```

Stop at the Phase 2 gate. Do not begin annotation conversion or model work.
