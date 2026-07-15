# Leakage Audit

## Exact overlap

| Key | Train/test overlap |
| --- | --- |
| Filename | 0 |
| Capture timestamp | 0 |
| SHA-256 | 0 |

## Pairs within 60 seconds

| Relation | Observation A | Observation B | Seconds |
| --- | --- | --- | --- |
| within_train | 20120330063134Lh.jpeg | 20120330063154Uh.jpeg | 20 |
| cross_train_test | 20130208063154Uh.jpeg | 20130208063134Lh.jpeg | 20 |
| within_train | 20130303063134Lh.jpeg | 20130303063154Uh.jpeg | 20 |
| within_train | 20140615195814Mh.jpeg | 20140615195854Bh.jpeg | 40 |
| within_train | 20141013195834Ch.jpeg | 20141013195854Bh.jpeg | 20 |
| within_train | 20150625082014Th.jpeg | 20150625082034Lh.jpeg | 20 |
| cross_train_test | 20150913082014Th.jpeg | 20150913082034Lh.jpeg | 20 |
| within_train | 20151128133714Th.jpeg | 20151128133734Ch.jpeg | 20 |
| within_test | 20160327133714Th.jpeg | 20160327133734Ch.jpeg | 20 |
| within_train | 20160430133714Th.jpeg | 20160430133734Ch.jpeg | 20 |
| within_train | 20171007133710Th.jpeg | 20171007133730Ch.jpeg | 20 |
| cross_train_test | 20201228202430Ch.jpeg | 20201228202510Mh.jpeg | 40 |
| within_train | 20211229120130Ch.jpeg | 20211229120210Th.jpeg | 40 |

The cross-train/test pairs are recorded, not removed, moved, quarantined, or
excluded. Their exclusion policy is explicitly deferred to Phase 2 split
creation. Test images were inspected only for decode integrity, dimensions,
hashes, filenames, and capture timestamps; no test quality overlays or
preprocessing decisions were produced.
