# Microscopy Analysis roadmap

The goal is a repeatable workflow for analyzing tau pathology and microglial
markers in multichannel confocal images of mouse brain. The app already opens
ND2 and OME-TIFF, measures native 2D planes, and exports overlays and tables.
Public benchmarks support DAPI nucleus segmentation and Iba1 center detection.
Lab accuracy remains unverified.

## 1. Secure labeled mouse-brain images for AT8 and HCAR2

- **AT8.** Prioritize the mouse tauopathy study with existing expert masks.
  Look for the paired raw images, masks, animal IDs, and annotation protocol.
  Use the public unlabeled mouse AT8 images to inspect how the experimental
  human-trained model behaves on mouse tissue.
- **HCAR2.** Record the lab's rabbit anti-HCAR2 antibody catalog number and
  acquisition settings. Follow the rabbit-antibody mouse-brain study leads
  for raw protein fluorescence and existing masks or regions of interest.
  Record what each reference label represents before choosing a model target.
- Verify channel identity, image-to-label alignment, pixel size, label
  provenance, and permitted use for each source. Use existing annotations.
  Record any missing image–label pairs in the source audit.

See the [matched-label source audit](matched-label-sources.md) and
[AT8 experiment](at8-pretraining.md).

## 2. Train and compare marker-specific models

- Start with AT8-positive area within tissue. Compare a tissue-restricted
  threshold with training from scratch and adaptation of the experimental
  checkpoint. Track missed positive regions as well as false positives on
  reference-negative tissue.
- Choose the HCAR2 output from the available labels. Region annotations can
  support signal-area evaluation. Cell counts require cell-level references.
  Use the app's current signal measurements as the initial baseline.
- Split by animal before training, keep adjacent planes together, and set
  thresholds on development data. Save split manifests, settings, model
  versions, and per-animal results. Add candidate models to the optional
  app comparison after checking their performance on reserved public data.

## 3. Validate on lab images with existing references

- Reserve lab specimens with existing expert masks, counts, or regions of
  interest. Confirm channel assignments and record brain region, staining
  batch, acquisition settings, and the reference protocol. Report which
  marker and measurement each reference can assess.
- Compare DAPI instance matches and split/merge errors, Iba1 center matches
  and count error, and AT8 and HCAR2 signal overlap and missed positives where
  matching references exist. Report per-animal variation. Use unannotated
  ND2 images for overlay review and export checks.

See the [detection validation workflow](detection-validation.md).

## 4. Pilot the workflow and expand measurements

- Run a full lab pilot from ND2 import and channel confirmation through
  overlay review and batch export. Measure turnaround time and capture the
  detector version, calibration, and settings with each result.
- If the lab workstation needs more compute, pilot an authenticated job
  queue on a lab-approved machine. Start with job status, result downloads,
  and an explicit policy for storing and removing microscopy files.
- Extend the panel as the lab's questions and reference data warrant.
  Candidates include CD68 puncta within validated Iba1 regions, comparisons
  of MC1 and AT8 signal in co-stained tissue, and 4HNE signal quantification.
  Validate cross-plane linking before reporting whole-stack object counts.
