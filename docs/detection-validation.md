# Detection comparison and validation

The user confirmed DAPI/Iba1/CD68/MC1 channel identities on 2026-11-03. The lab
preset retains its original filename for compatibility but now records confirmed
mapping. Algorithm validity is separate and remains experimental/unvalidated.

## Comparison workflow

Open the image and native Z plane in the multichannel inspector. In panel
settings, click **Apply candidate starting points (unvalidated)**, then adjust
the available parameters. Click **Compare original baseline with current
settings**. This shows raw data, the original default detector and the candidate
on the same native plane. Contrast controls do not affect detection or intensity
measurements. The baseline is the old default configuration with the current ROI,
not a previously hand-tuned run.

Candidates:

- DAPI: original watershed remains the default. A smoothed/background-subtracted
  candidate is available but showed shrinkage toward bright nuclear interiors
  in the 746 crop and is not recommended as a default. Pretrained StarDist ran
  successfully on 746/Z=23 and gives a promising visual comparison, pending
  reference-based accuracy measurement.
- Iba1: smoothed/background-suppressed intensity and hysteresis thresholding.
  Weak foreground must connect to strong foreground; this can preserve processes
  but can also connect background. Signal regions are not individual microglia.
- CD68: background-suppressed peaks as watershed seeds, followed by area cleanup.
  Minimum area and seed separation influence splitting/merging. This is a puncta
  baseline, not a claim to distinguish individual lysosomes beyond resolution.
- MC1: smoothed/background-suppressed threshold mask; area/fraction and intensity
  are useful exploratory outputs. Disconnected regions are not tangle counts.

Gaussian sigma and peak distances are pixel units. Manual thresholds for candidate
methods are in processed intensity units; native intensity thresholds are used
only by the original threshold method. Evidence and parameters are exported.
Measurements still use original source values, with optional scalar/ROI-based
background subtraction. Background suppression for segmentation is distinct from
background subtraction for quantitative intensity.

`robust_otsu` caps histogram values at the 99.5th percentile only when computing
the threshold. It reduces the influence of extreme bright artifacts but can
increase false positives. It does not alter the native measurement values.
Candidate starting points are review tools, not automatically accepted settings.

Algorithm references: scikit-image `apply_hysteresis_threshold`, `peak_local_max`
and `watershed` documentation. No new training or biological classification is
performed by these methods.

## Actual accuracy evaluation

In **Validate against a reviewed reference mask**, enter the local TIFF path,
select the marker, and choose the reference type. It must represent the exact
same file, selected native plane, full-frame coordinates and registration.

- Foreground: binary 0/1 or 0/255 mask; returns binary Dice and IoU only.
- Instances: nonnegative integer labels, 0 for background, a distinct positive
  ID per reviewed object; returns object precision/recall/F1 at IoU >= 0.50,
  count errors and foreground metrics.

The report includes source/reference SHA256, panel/settings and native selection.
When a comparison is current, both baseline and candidate are evaluated against
the same reference. Download the validation JSON. A result applies only to that
reference/plane; it does not mark the whole pipeline validated. Do not treat an
automatic prediction as an independent reference.

Use representative crowded/sparse/dim/background crops or full planes across
multiple mice and staining batches. Decide the target definitions with the
mentor, tune on a development subset, and reserve different mice for final
evaluation. Full-plane TIFF is required by this initial evaluator; an isolated
  crop must be placed into full-frame coordinates with its exact analysis ROI
  selected before evaluation. Both truth and predictions are restricted to that
  ROI; clipped boundary objects remain counted and should be reviewed. Do not
  interpret unlabeled pixels outside a crop
as reviewed negative tissue.

The comparison-generation script writes aligned native planes, baseline/candidate
label masks, a review CSV, settings and source hashes into a new output directory:

```bash
uv run python scripts/compare_lab_detection.py --data-directory "/path/to/ND2s" --output results/new-comparison
```

Results generated without reviewed reference masks are a **technical comparison**,
not a measured accuracy improvement. Original images and previous run outputs are
preserved. Synthetic algorithm tests verify defined behavior only.

## Verification on 2026-11-03

- Regression suite: 106 passed; Ruff clean. UI test exercises baseline/candidate
  comparison, aligned reference-mask evaluation, SHA256 evidence and ZIP export.
- Local native-plane comparisons completed for 746/Z23, 755/Z26 and 756/Z31.
  Initial comparisons exposed a DAPI shrinkage regression and an MC1 threshold
  outlier failure; the candidate starting points retain original DAPI watershed
  and offer robust histogram thresholding for signals. Both old and candidate
  methods remain selectable.
- Official registered StarDist `2D_versatile_fluo` weights downloaded and loaded;
  CPU inference completed on 746/Z23, producing 643 instance labels versus 567
  watershed labels. The count difference is not accuracy evidence. Its cropped
  boundary comparison appears promising but requires expert annotation.
- The signal candidate detects more weak structures and can also increase false
  detections. No method is designated a validated winner from appearance alone.
- Reviewed reference masks: absent. Numerical lab accuracy, cross-mouse
  generalization and mentor approval remain unverified.
