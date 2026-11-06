# Target-matched adaptation and counting plan

**Goal:** Adapt pretrained DAPI segmentation with public CSRefiner labels and
establish a separate Iba1 cell-count/location benchmark using ACCT human points.

**Spec:** ../../matched-label-sources.md; user approved recommendations and native
execution. Use the existing feature worktree and isolated Cellpose environment.

**Architecture:** Target-specific dataset adapters create hashed manifests and
split definitions before inference/training. Fixed pretrained and adapted models
are compared using shared metrics; Iba1 points are never converted into invented
cell-boundary references. Retain all datasets and artifacts outside tracked code.

## Constraints and decisions

- No user or assistant annotation. No changes to lab detector defaults.
- CSRefiner test labels are binary: evaluate foreground Dice/IoU only there.
- Reserve four instance-labeled patches for development validation; train using
  the remaining eligible patches after excluding overlap with evaluation crops.
- Check coordinate overlap and decoded-pixel duplicates across splits; published
  train/test designation alone is insufficient. One section is not independent
  mouse validation, and pretrained-model overlap is unknown.
- One preset adaptation: cpsam_v2, 100 epochs, batch 1, learning rate 1e-5,
  weight decay .1, seed 42, min_train_masks 1. Follow installed training API.
  Record deviations required by GPU memory; don't tune using held-out scores.
- ACCT: one primary plane per ROI file (exact acquisition name match); assess
  that plane against human field points. Other planes remain linked auxiliary
  images, not additional independent observations. Mark imperfect focus coverage
  as a limitation. No morphology validation from point labels.

## Tasks

1. **Dataset preparation** — create src/microscopy_benchmark/target_data.py and
   tests/test_target_data.py. Verify archive checksum, use provided instance and
   binary masks, reject missing/ambiguous pairs, parse coordinates, reserve data,
   exclude overlapping/duplicate training crops, preserve hashes. Fetch ACCT
   pinned revision and parse ImageJ multipoint ROIs with roifile, checking image
   pairing and coordinate bounds. Test overlap, split behavior and hash changes.
2. **DAPI adaptation** — scripts/adapt_dapi.py runs isolated Cellpose training and
   original/adapted inference with frozen settings and weight hashes. Evaluate
   instance validation and semantic-only official test in a separate main-env
   script. Include watershed and StarDist references, per-image artifacts and
   matched-contrast overlays. Test reference-type-safe scoring/report logic.
3. **Iba1 counting** — add point-based count/location evaluation in
   src/microscopy_benchmark/point_metrics.py and tests/test_point_metrics.py;
   run fixed soma-oriented and Cellpose candidates on primary planes. Radius
   matching is diagnostic and explicitly in pixels; don't optimize on these ten
   fields. Export human/predicted point overlays and per-field counts.
4. **Verification/report** — full tests, Ruff, independent code review required
   by executing-plans/requesting-code-review skills, inspect artifacts, report
   failures as well as gains and commit the local work. No deployment.

## Execution result

All four tasks completed natively. See ../../target-matched-experiments.md for
the fixed training protocol, actual scores and limitations. 147 tests and Ruff
passed. Independent review's loss-record finding was fixed and the completed
artifact repaired without changing model weights or segmentation scores.
