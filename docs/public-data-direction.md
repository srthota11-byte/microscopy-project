# Public-data development direction

Updated 2026-11-06 from the user's supplied Gemini conversation and explicit
preference: the user does not want to draw labels. Use existing annotated data.
The supplied conversation is context, not an independently verified specification.

## Intended application

Build on the existing ND2 multichannel inspector and measurements for mouse brain
fluorescence confocal IHC. Confirmed panel: DAPI, Iba1, CD68, MC1. Goals include
nucleus counting, appropriate cell/signal segmentation, and per-channel intensity,
area and spatial measurements. Adapt pretrained models rather than train an
architecture from scratch. Manual annotation is optional, not a prerequisite.

## Research shortlist and task boundaries

- BBBC039v1: existing configured benchmark; 200 Hoechst fluorescence fields of
  U2OS cells, approximately 23,000 annotated nuclei. Suitable for general nuclei
  instance evaluation, not a mouse brain or DAPI-specific validation cohort.
  https://bbbc.broadinstitute.org/BBBC039
- Fluorescent Neuronal Cells v2: prioritize inspection as a brain-tissue supplement.
  Rodent brain fluorescence images; publication reports 1,874 images, 750 labeled.
  Binary masks and polygon/count formats are available; do not assume a binary
  mask separates touching instances. Verify files, biological targets, matching,
  acquisition, animal grouping, license and usable pair count before admission.
  The collection names green/yellow/red do not define this lab's antibody mapping.
  https://amsacta.unibo.it/id/eprint/7347/
  https://www.nature.com/articles/s41597-024-03005-9
- Mouse Brain Microscopy Dataset for 3D-GUSL: published images and segmentation
  annotations for lectin, c-Fos and TH in light-sheet microscopy. A later 3D
  cross-domain benchmark, not matching labels for Iba1/CD68/MC1 confocal images.
  https://zenodo.org/records/23201343
- CellSeg3D mesoSPIM: expert-annotated 3D mouse neuronal fluorescence benchmark
  (2,632 TPH2-tdTomato positive cells). Not DAPI nuclei or Iba1 microglial labels.
  https://elifesciences.org/articles/99848
- Iba1-specific candidates require a separate annotation/access audit. ACCT offers
  Iba1 training/test material and observer count files; confirm modality and label
  semantics before use. StainAI's full image/mask release is not established by
  its paper: other data and code are available on request, so it is not a ready
  public download for this workflow.
  https://github.com/tkataras/ACCT-Data-Repository
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11926354/

## Recommended next experiment (not implemented by this note)

1. Audit and import a labeled FNC v2 subset alongside BBBC039. Preserve native
   images, annotation type, source metadata, hashes and published splits. Check
   animal/section grouping and model pretraining overlap before any independent
   generalization claim. Never tune on the held-out evaluation set.
2. Compare existing watershed and pretrained StarDist with a version-pinned
   pretrained Cellpose candidate. Fine-tune only if development results justify
   it, using public training labels. Match metrics to binary vs instance labels;
   report object F1, count error and foreground Dice/IoU where supported.
3. Run candidates on the lab ND2s for exploratory overlays. Public test scores
   do not establish accuracy on these unlabeled lab images. Keep those claims
   separate without asking the user to create labels.
4. Treat Iba1 soma/process masks, CD68 puncta, and MC1 signal regions as separate
   tasks. Do not turn each positive region into a cell or tau tangle. Whole-cell
   microglial processes need task-specific evidence; generic cell models cannot
   be assumed to recover them. Quantify intensities from native pixels, not
   display-normalized or augmented images.

## Corrections to the supplied example

The pasted Cellpose code uses an older interface and ambiguous channel indexing.
Current Cellpose-SAM documentation says it takes the first three channels and
truncates additional ones; prepare explicit task-specific inputs and retain all
four original channels for measurement. Pin and verify the actual installed API.
https://cellpose.readthedocs.io/en/latest/settings.html

Channel dropout/noise augmentation does not establish correction of optical
bleed-through or autofluorescence. Keep experimental controls and signal
correction distinct from model robustness experiments. Maximum projection can
merge objects from different depths; begin with defined native 2D planes and
report their scope, with volumetric analysis a separate extension.

No downloads, model installations, training, UI changes or new accuracy results
were produced by this research note. Assistant-drawn draft masks remain excluded
from reviewed references and training data.
