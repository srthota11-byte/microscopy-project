# Ordered Iba1 improvement experiment

User approved native execution of settings tuning, point-supervised training,
and joint count/location evaluation. Existing public point labels only. No lab
defaults or morphology claims. Follow writing-plans/executing-plans and TDD.

## Frozen design

- Hash-sort the six mouse IDs with `sha256('iba1-42:'+mouse_id)`: first three
  mice train, next one develops settings/thresholds, final two evaluate. Keep all
  fields/focal planes of one mouse together. Freeze before inference/training.
- Actual IDs: train426/428/442 (4 fields), development462 (3 fields),
  evaluation460/443 (3 fields). Prior baseline scores for all fields were viewed;
  this is animal-separated development evaluation, not a fresh independent test.
- Step1: compare flow thresholds .4/.8 and cellprob thresholds0/-1/-2, six
  configurations. Select only by development macro pointF1 at16px, then lower
  countMAE, then stable configurationID. Save selection before evaluation.
- Step2: ImageNet-pretrained ResNet18 encoder, small multi-scale heatmap head.
  Existing human clicks create Gaussian center targets (sigma3px), never boundary
  masks. Train only four training fields using synchronized random256x256 crops,
  flips/90-degree rotations and modest intensity augmentation. Fixed1000steps,
  batch4,AdamWlr1e-4,wd1e-4,seed42. Final weights, no checkpoint selection.
- Select peak threshold from .1/.2/.3/.4/.5 using development points only;
  min peak separation6px. CenterNet-style Gaussian focal loss. Count/location
  detector only; no soma/process outlines. Small data imply uncertain transfer.
- Step3: evaluation mice receive defaultCellpose, selectedCellpose and point
  detector once choices are frozen. Primary pointF1 at16px; countMAE,bias,
  precision/recall; fixed8/24px sensitivity. Keep reference hashes/settings/weights
  and per-field overlays. Never tune to match the evaluation count total.

## Tasks and files

1. src/microscopy_benchmark/iba1_experiment.py and tests/test_iba1_experiment.py:
   freeze mouse groups; hash-check native sources; select configurations without
   evaluation access; prepare inference-only payloads. Tests for grouped mice,
   forbidden selection cohorts, stable selection, Gaussian centers and peak NMS.
   scripts/tune_iba1_cellpose.py: isolated pinned model, development grid first,
   then selected/default evaluation inference.
2. scripts/iba1_point_network.py, scripts/train_iba1_points.py and worker_tests/:
   pretrained encoder/head, focal loss, synchronized augmentation, tiled weighted
   inference, checkpoint/provenance; tests for heatmap/loss/output and coverage.
3. src/microscopy_benchmark/iba1_experiment.py: score/selection/report commands;
   actual runs in order, full tests/Ruff, fresh independent review as required
   by executing-plans/requesting-code-review skills, inspect results, document
   limitations and commit. No requirement for user annotations.

## Completed

All three tasks executed in order. Development selected CPflow.8/prob-1,
then trained point model on625 clicks from4fields/3mice, selected threshold.2
on development only, and evaluated3fields/2othermice. MacrofieldpointF1:
.5948default,.7183tuned,.8291point; countMAE69,26,16. See
../../iba1-ordered-improvement.md. Main153tests and isolated3networktests passed,
Ruff clean, independent review found no important defects. No app promotion.
