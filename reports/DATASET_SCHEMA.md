# Dataset Schema

## Raw layout

- Train images: `MAGFiLO_1.0_Kaggle_2026/train/train_images`
- Test images: `MAGFiLO_1.0_Kaggle_2026/test/test_images`
- Annotation JSON: `MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json`

## COCO-like annotation model

- `images`: string `id`, `file_name`, `url`, `width`, `height`, and
  `date_captured`. The prefix before `-` in `id` is retained as
  `annotation_batch_id`.
- `annotations`: UUID-like `id`, string `image_id`, polygon `segmentation`,
  `[x, y, width, height]` `bbox`, pixel `area`, `category_id`, `iscrowd`, and an
  auxiliary flat-coordinate `spine`.
- `categories`: four declared chirality labels.

Polygon rings use COCO's legal implicit closure. The audit constructs the
closing segment for topology checks but does not append or rewrite vertices.

| ID | Name |
| --- | --- |
| 1 | Left |
| 2 | Right |
| 3 | Unidentifiable |
| 4 | Ambiguous |

## Observation identity

`group_id` is the Unicode-normalized, case-folded filename stem. Every COCO
record remains addressable by `record_id`; records in the same group are
independent annotation variants, not duplicate files. `temporal_cluster_id` is
metadata for the later Phase 2 leakage policy and does not exclude any file.

## Phase 0 boundaries

There are no semantic-mask files or split manifests created by this audit.
Rasterization is in-memory and is used only for validation, pairwise agreement,
fixed-size fidelity measurement, and train-only representative overlays.
