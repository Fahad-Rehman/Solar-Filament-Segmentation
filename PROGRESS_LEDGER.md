# Progress Ledger

Last updated: 2026-07-15

## Current phase gates

- Phase 0 — repository, environment, dataset, annotation, and leakage audit: **complete; gate passed**.
- Phase 1 — deterministic canonical manifest: **complete; gate passed**.
- Phase 2 — leakage-safe grouped development split and temporal quarantine: **complete; gate passed**.
- Phase 3, annotation conversion, model-weight download, inference, training, and submission generation: **not started and not authorized**.

## Repository state

- Project root: `/home/fahad/projects/solar filament competition`.
- Current branch: `main`.
- Phase 0 implementation commit: `0d184f3 data: implement phase 0 dataset and leakage audit`.
- Baseline at the start of Phase 1: `ae665f5 chore: exclude generated audit artifacts`.
- Phase 1 implementation commit and Phase 2 baseline: `7716941 data: add canonical dataset manifest`.
- The immutable raw dataset remains under `MAGFiLO_1.0_Kaggle_2026/` and is ignored by Git.
- `EXPERIMENT_REGISTRY.csv` still contains exactly `yolo26s_baseline` and `mask2former_baseline`, both `planned`, with zero completed full runs. Its SHA-256 remains `4c278ac5d340b0f26fa4b56696bbddfc6390b68f208d4fe9ea52091fe936e46a`.

## Phase 0 verified facts

- The raw snapshot contains 888 files (887 JPEGs and one annotation JSON), totaling 750,973,628 bytes. Its deterministic SHA-256 is `b59840e0866f6ba879562f9e02c6bdf9405923c1d9b484b994757130a4a41811`.
- All 707 train and 180 official-test images passed the Phase 0 2048×2048 grayscale JPEG decode/integrity checks. No exact image hashes are duplicated.
- The COCO-like JSON contains 1,154 image records for 707 physical train observations and 8,199 polygon-instance annotations.
- Physical-observation annotation multiplicity is 411 groups with one record, 145 with two, and 151 with three; 296 physical observations have independent repeated variants.
- Category counts are Left 2,535; Right 2,590; Unidentifiable 3,074; Ambiguous 0.
- Geometry and audit checks found zero fatal issues and 74 containing-but-non-tight bbox warnings. The warnings did not alter source annotations.
- Thirteen temporal pairs fall within the inclusive 60-second evidence window: nine within train, one within test, and three across train/test.
- The cross-set pairs are `20130208063154Uh.jpeg` / `20130208063134Lh.jpeg` (20 s), `20150913082014Th.jpeg` / `20150913082034Lh.jpeg` (20 s), and `20201228202430Ch.jpeg` / `20201228202510Mh.jpeg` (40 s).
- The host-terminal CUDA gate subsequently passed. The recorded real tensor operation was a synchronized 64×64 CUDA matrix multiplication on an NVIDIA GeForce RTX 5080 (compute capability 12.0), using PyTorch 2.12.1+cu132; result checksum `65509.328125`. The recorded driver is 595.71.05 with 16,303 MiB total and 15,368 MiB free at the probe. This supersedes the earlier sandbox-scoped `context_unavailable` observation.

## Phase 1 implementation and verified facts

- The canonical builder is `src/filament_pipeline/data/canonical_manifest.py`, invoked through `scripts/build_canonical_manifest.py --config configs/phase1.toml`.
- Parquet is mandatory and uses the dedicated pinned dependency `pyarrow==25.0.0` from `requirements/phase1.txt`; no fallback format is permitted.
- The train manifest has one row per source COCO image record: 1,154 rows, 707 physical `group_id` values, and 1,154 unique independent `annotation_set_id` values.
- The official-test manifest has 180 metadata-only rows for 180 physical observations. The combined manifest has 1,334 rows for 887 physical observations.
- The explicit 39-column schema is published in `data_processed/canonical/manifest_schema.json`; typed Parquet and inspectable CSV representations have identical columns, values, and deterministic ordering.
- All 8,199 source annotation relationships, 8,199 polygon rings, 648,290 vertices, category counts, and source-stored area aggregates are preserved without merging, selection, consensus, repair, or conversion.
- All train rows have `split=unassigned`; all official-test rows have `split=official_test`. No train or validation assignment exists.
- Official-test annotation IDs, variant fields, counts, and polygon/area aggregates are null. Phase 1 performed no qualitative test inspection, mask generation, intensity analysis, preprocessing comparison, inference, or model work.
- Phase 0 temporal IDs are preserved: 874 clusters (861 singletons and 13 two-member clusters). The three cross-set pairs share their original cluster IDs (`TC-0051`, `TC-0101`, and `TC-0158`) and are flagged on both sides.
- Phase 1 did not move or exclude near-test files; it deferred their policy to Phase 2. Phase 2 now assigns the three labeled groups to a manifest-only quarantine without changing raw files.
- No exact train/test filename, capture-timestamp, or SHA-256 overlap exists. No identical image hash appears under different filenames.
- The raw snapshot remained byte-for-byte identical to Phase 0, and all consumed Phase 0 evidence files retained their input checksums.
- Two separate CLI invocations produced byte-identical SHA-256 values for all nine canonical artifacts. Each invocation also performs two isolated staged writes and compares every artifact before publication.
- Dedicated unit and end-to-end contract tests cover row/group counts, complete source and variant preservation, stable identifiers, group consistency, train/test non-overlap, temporal flags, metadata-only test rows, split boundaries, CSV/Parquet parity, ordering, deterministic checksums/rebuilds, raw immutability, Phase 2 prohibitions, and the experiment registry.
- The complete Phase 0 + Phase 1 suite passes all 65 tests. Source/script/test compilation succeeds, `pip check` reports no broken requirements, and `git diff --check` reports no whitespace errors.

## Phase 1 outputs

Exactly nine generated artifacts are published under `data_processed/canonical/` (in addition to the pre-existing scaffold `.gitkeep`):

1. `train_manifest.csv`
2. `train_manifest.parquet`
3. `test_manifest.csv`
4. `test_manifest.parquet`
5. `canonical_manifest.csv`
6. `canonical_manifest.parquet`
7. `manifest_schema.json`
8. `manifest_summary.json`
9. `manifest_checksums.json`

The detailed policy and Phase 2 handoff are documented in `reports/CANONICAL_MANIFEST.md`.

## Phase 2 implementation and verified facts

- The grouped split builder is `src/filament_pipeline/data/grouped_split.py`, invoked through `scripts/create_grouped_split.py --config configs/phase2.toml`.
- Phase 2 consumes and verifies the committed Phase 1 checksums, reads the typed canonical Parquet manifest, and never overwrites a canonical artifact.
- The split operates first at physical `group_id` granularity and then at the higher-level `temporal_cluster_60s_id`. All annotation variants and all nine eligible within-train temporal pairs stay atomic.
- The three test-connected labeled groups are `20130208063154uh`, `20150913082014th`, and `20201228202430ch`. They are assigned `quarantine_test_temporal`, representing 3 physical observations, 3 records, 18 instances, and 3 temporal clusters.
- Quarantine is manifest-only. No source file was removed, moved, renamed, modified, or copied, and any future final-retraining use remains deferred pending organizer clarification.
- After quarantine, 704 eligible physical observations occupy 695 temporal assignment units. The frozen allocation is 598 `development_train` groups and 106 `validation` groups.
- Validation contains 15.0568% of eligible physical observations, inside the configured 14%–16% range.
- Exact record/instance/temporal-cluster counts are: development train 974/6,924/590; validation 177/1,257/105; quarantine 3/18/3; official test 180/0/179.
- All 1,154 labeled records and all 8,199 source annotation relationships are partitioned exactly once. Official test remains isolated with all 180 metadata-only records.
- No `group_id`, `physical_image_id`, image SHA-256, or development temporal cluster crosses assignments.
- Candidate scoring uses only labeled-train physical summaries. Official-test rows are excluded. The selected candidate is index 2750 of 4,096 under seed 2026, with validation assignment SHA-256 `5dc2a4481ce3c58c7bfb5114842ed9146588189638ac4ac1c6e4abe75bfdc2d8`.
- Distribution balance covers source site suffix, calendar year, annotation multiplicity, median instance count, median foreground fraction, median polygon vertices, and aggregate chirality proportions. Drift is reported but is not a fatal heuristic threshold.
- Typed Parquet and inspectable CSV values, schemas, and row order match. Each invocation writes two isolated artifact sets and requires all 13 output hashes to match before publication.
- The raw snapshot remains `b59840e0866f6ba879562f9e02c6bdf9405923c1d9b484b994757130a4a41811`; canonical Phase 1 checksums and `EXPERIMENT_REGISTRY.csv` remain unchanged.
- Dedicated Phase 2 unit, negative-leakage, and end-to-end contract tests cover all 22 required areas. No Phase 3, conversion, model, inference, prediction, or training artifact exists.
- The complete Phase 0 + Phase 1 + Phase 2 suite passes all 90 tests. Cross-process rebuilds under `PYTHONHASHSEED=1` and `PYTHONHASHSEED=987654` produce identical hashes for all 13 outputs; compilation, dependency, and Git whitespace checks also pass.

## Phase 2 outputs

Exactly 13 generated artifacts are published under `splits/` (in addition to the pre-existing scaffold `.gitkeep`):

1. `group_assignments.csv`
2. `group_assignments.parquet`
3. `development_train_manifest.csv`
4. `development_train_manifest.parquet`
5. `validation_manifest.csv`
6. `validation_manifest.parquet`
7. `quarantine_test_temporal_manifest.csv`
8. `quarantine_test_temporal_manifest.parquet`
9. `official_test_manifest.csv`
10. `official_test_manifest.parquet`
11. `split_summary.json`
12. `split_schema.json`
13. `split_checksums.json`

The method, balance tables, notebook warning, checksums, and deferred policy are documented in `reports/SPLIT_AUDIT.md`.

## Remaining blockers and uncertainties

- There is no blocker to the completed Phase 2 gate.
- The official sample submission, submission encoding, evaluator/metric implementation, matching thresholds, and tie-breaking rules are not available locally.
- Organizer policy for independent annotation variants remains unknown; all variants remain preserved independently.
- Future final-retraining use of the three quarantined observations remains deferred pending organizer clarification.
- Filename site suffixes are recorded as source metadata but have no locally available authoritative observatory-name mapping.
- Mask2Former backbone selection remains deferred. Neither planned model experiment has started.

## Verification commands

```bash
cd '/home/fahad/projects/solar filament competition'
solar-env/bin/python -m pip install -r requirements/phase2.txt
solar-env/bin/python scripts/create_grouped_split.py --config configs/phase2.toml
solar-env/bin/python -m unittest discover -s tests -p 'test_*.py' -v
solar-env/bin/python -m pip check
git status --short
git diff --stat
git diff --check
```

Stop at the Phase 2 gate. Do not begin Phase 3, annotation conversion, or model work without explicit authorization.
