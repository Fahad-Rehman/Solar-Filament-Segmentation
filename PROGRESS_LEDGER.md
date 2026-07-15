# Progress Ledger

Last updated: 2026-07-15

## Current phase gates

- Phase 0 — repository, environment, dataset, annotation, and leakage audit: **complete; gate passed**.
- Phase 1 — deterministic canonical manifest: **complete; gate passed**.
- Phase 2 — grouped split creation and near-test exclusion policy: **not started and not authorized**.
- Annotation conversion, model-weight download, inference, training, and submission generation: **not started**.

## Repository state

- Project root: `/home/fahad/projects/solar filament competition`.
- Current branch: `main`.
- Phase 0 implementation commit: `0d184f3 data: implement phase 0 dataset and leakage audit`.
- Baseline at the start of Phase 1: `ae665f5 chore: exclude generated audit artifacts`.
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
- No near-test file was removed, moved, excluded, or quarantined. Phase 2 must resolve the exclusion/quarantine policy before grouped split creation.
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

## Remaining blockers and uncertainties

- There is no blocker to the completed Phase 1 gate.
- The official sample submission, submission encoding, evaluator/metric implementation, matching thresholds, and tie-breaking rules are not available locally.
- Organizer policy for independent annotation variants remains unknown; all variants remain preserved independently.
- Phase 2 must explicitly choose and document the handling of the three train observations temporally connected to official test.
- Filename site suffixes are recorded as source metadata but have no locally available authoritative observatory-name mapping.
- Mask2Former backbone selection remains deferred. Neither planned model experiment has started.

## Verification commands

```bash
cd '/home/fahad/projects/solar filament competition'
solar-env/bin/python -m pip install -r requirements/phase1.txt
solar-env/bin/python scripts/build_canonical_manifest.py --config configs/phase1.toml
solar-env/bin/python -m unittest discover -s tests -p 'test_*.py' -v
solar-env/bin/python -m pip check
git status --short
git diff --stat
```

Stop at the Phase 1 gate. Do not begin Phase 2 without explicit authorization.
