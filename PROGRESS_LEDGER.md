# Progress Ledger

## Phase 0 — Repository and dataset audit

Status: **dataset audit passed; Phase 0 gate pending host CUDA tensor verification**

Last updated: 2026-07-15

### Verified facts

- The project root is `/home/fahad/projects/solar filament competition`; Git is initialized on branch `master` with no commits yet.
- The immutable raw dataset remains at `MAGFiLO_1.0_Kaggle_2026/` and is ignored by Git.
- The raw snapshot contains 888 files (887 JPEGs plus one annotation JSON), totals 750,973,628 bytes, and remained byte-for-byte unchanged across the audit.
- All 707 train and 180 official test images decode as 2048×2048 grayscale JPEGs. There are no corrupt images, missing image references, or exact duplicate image hashes.
- The COCO-like JSON contains 1,154 image records for 707 physical train observations and 8,199 polygon-instance annotations.
- Annotation-record multiplicity is 411 observations with one record, 145 with two, and 151 with three; 296 observations therefore have independent repeated annotation records.
- Four categories are declared and three are populated: Left 2,535; Right 2,590; Unidentifiable 3,074; Ambiguous 0.
- Geometry, rasterized-area, bbox-containment, annotation-agreement, foreground-distribution, and 1024 fixed-resize fidelity checks completed. The audit found 0 fatal issues and 74 non-tight-bbox warnings; every bbox still contains its polygon.
- The audit generated 24 deterministic representative train image-mask overlays. No official-test qualitative overlays were created.
- Exact train/test filename, timestamp, and SHA-256 overlap are all zero.
- Thirteen temporal pairs fall within the inclusive 60-second audit window: 9 within train, 1 within test, and 3 cross train/test.
- The three cross train/test pairs are `20130208063154Uh.jpeg` / `20130208063134Lh.jpeg` (20 s), `20150913082014Th.jpeg` / `20150913082034Lh.jpeg` (20 s), and `20201228202430Ch.jpeg` / `20201228202510Mh.jpeg` (40 s).
- Those pairs were recorded only. No source file was removed, moved, quarantined, or excluded; their exclusion policy remains deferred to Phase 2 split creation.
- The Phase 0 environment contains Python 3.12.3, PyTorch 2.12.1+cu132, torchvision 0.27.1+cu132, and all pinned audit dependencies. `pip check` reports no broken requirements.
- The sandbox-scoped environment probe correctly reports CUDA as `context_unavailable` and `host_gpu_assessment` as `not_determined`; it does not claim the host GPU is absent.
- The dataset audit exited successfully, all 38 tests pass, source compilation passes, and no split, annotation conversion, model weight, checkpoint, prediction, or training artifact exists.
- `EXPERIMENT_REGISTRY.csv` contains exactly the two authorized experiments, both `planned`, with zero completed full runs.

### Inferences

- The normalized filename stem is a stable physical-observation `group_id` for the inspected data; all independent records sharing it must remain together later.
- Capture-time proximity is an event-level leakage risk flag, not proof of identical imagery.
- Non-tight stored bboxes require care during later conversion, but the 74 findings do not invalidate the source polygons because containment passed.

### Assumptions

- Seed `2026` remains the fixed deterministic seed.
- Test access in Phase 0 is restricted to filename/timestamp metadata, hashes, dimensions, format/mode, and decode integrity.
- The 60-second policy is evidence only until the Phase 2 grouped split is explicitly authorized.
- Independent annotation variants remain separate; Phase 0 does not merge or choose among them.

### Remaining blockers

- A real CUDA tensor operation, GPU model, driver, compute capability, and available VRAM must be captured from the normal host/VS Code terminal. Sandbox device inaccessibility is not host evidence.
- The official sample submission, exact submission encoding, authoritative metric implementation, matching thresholds/tie-breaking rules, and organizer policy for independent annotation variants are not available locally.

### Required action to close the Phase 0 gate

Run the host-terminal command below from a normal VS Code terminal. It performs a real 64×64 CUDA matrix multiplication, synchronizes the device, records GPU/driver/total and free VRAM where available, and exits nonzero unless CUDA succeeds.

### Optional improvements

- Archive authoritative competition rules, sample submission, and evaluator artifacts once obtained.
- Request organizer clarification on independent annotation variants and near-simultaneous train/test observations.
- Arrange domain review of the highest-disagreement train annotation variants before later canonicalization decisions.

### Exact next command

```bash
cd '/home/fahad/projects/solar filament competition'
solar-env/bin/python scripts/verify_environment.py --require-cuda --device cuda:0 --output reports/data_audit/environment.json
```

Phase 0 explicitly prohibits split creation, annotation conversion, model-weight downloads, model training, and starting Phase 1. Work stops at this gate.
