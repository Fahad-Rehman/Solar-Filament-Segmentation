# Competition Sources and Artifact Status

Last checked locally: 2026-07-15

## Local source of truth

The downloaded raw dataset is intentionally immutable and remains in its original location:

- Train images: `MAGFiLO_1.0_Kaggle_2026/train/train_images/`
- Train annotations: `MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json`
- Official test images: `MAGFiLO_1.0_Kaggle_2026/test/test_images/`

The local package contains no sample submission, competition rules file, evaluator implementation, test annotations, or separate class/submission schema. Exact evaluator and submission behavior must therefore remain blocked rather than inferred.

## Public reference pages

- [IEEE Big Data 2026 Solar Filament Segmentation competition page](https://bigdataieee.org/BigData2026/cup/solar-filament-segmentation/) — public competition overview and high-level metric names.
- [MAGFiLO data guide](https://www.mlecofi.net/magfilo) — dataset provenance, naming, and annotation context.
- [NSO GONG H-alpha data documentation](https://nso.edu/data/nisp-data/h-alpha/) — observing-network and cadence context relevant to temporal leakage analysis.

These pages provide context but do not replace locally archived, versioned copies of the exact competition rules, submission schema, or scoring code.

## Missing authoritative artifacts

- Official sample submission file and required filename/column encoding
- Exact mask or polygon serialization rules
- Exact local metric implementation and aggregation policy
- Instance-matching thresholds and tie-breaking rules
- Required handling of multiple independent annotations for one physical observation
- Organizer policy for observations captured within the same short temporal window

Until these artifacts are obtained, Phase 0 may audit the dataset but must not implement or claim validation of the final competition submission encoder or evaluator.

## Test-set handling

The official test set is frozen. During Phase 0, inspection is limited to filenames, timestamps parsed from filenames, hashes, dimensions, and decode integrity. Test imagery must not be used to select preprocessing, thresholds, model settings, checkpoints, or qualitative examples.

