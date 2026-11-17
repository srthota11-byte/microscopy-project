# BBBC039 CPU nucleus segmentation benchmark

## Dataset and protocol

BBBC039v1 contains 200 fields of view of cultured human U2OS cells from a
chemical perturbation screen. The source distributes the Hoechst DNA channel
as 520 × 696, 16-bit TIFFs. The 50 official test TIFFs are single-plane and
uncompressed. Manual reference instances are stored in color-coded PNGs.
Broad releases this collection under CC0 and provides the official split
lists. [Broad BBBC039v1](https://bbbc.broadinstitute.org/BBBC039)

The evaluation includes **all 50 IDs in the official test list**, sorted by
identifier. There were zero test exclusions. It does not use the 100 training
fields or 50 validation fields for parameter selection. The archives are
checksummed before preparation. The benchmark checks test membership against
the published split file and checks every input image and reference hash.

The masks recycle colors across disconnected objects. The preparation and
benchmark decode them using 8-connected regions of equal first-channel
intensity, with zero as background, following the authors' example. The
published collection includes three blank annotations outside the test split.
Preparation retains these with zero references. [Authors' decoding example](https://gist.github.com/jccaicedo/15e811722fca51e3ae90e8b43057f075)

The fixed baseline matches the current LabLens classical nuclei defaults.
Each whole native plane runs on CPU with percentile scaling at 1 and 99.8,
global Otsu thresholding, a 32-pixel minimum foreground component size, and
distance-transform watershed with 5-pixel marker separation. The settings
come from the `baseline` section of `configs/smoke.toml`. There is no training,
threshold search, or evaluation-image tuning.

## Reproduce

From a checkout containing the benchmark files, with Python 3.11 and uv
available on a supported platform:

```bash
uv sync --locked --no-dev
uv run --locked --no-dev microscopy-benchmark prepare-bbbc039 \
  --data-directory data/bbbc039-baseline
uv run --locked --no-dev python -m microscopy_benchmark.bbbc039_baseline \
  --data-directory data/bbbc039-baseline --output results/bbbc039-baseline
```

Use a fresh output folder name for a second run. An internet connection is
needed on the first preparation to retrieve the pinned public archives.
The runner uses the CPU environment without optional model packages.

## Read the outputs

- `per-image.csv` contains reference/predicted counts, signed error
  (predicted minus reference), absolute error, TP/FP/FN, instance precision,
  recall and F1, and foreground Dice and IoU.
- `report.json` records the baseline configuration, split, archive and
  manifest checksums, relevant source-file hashes, dependency versions,
  aggregate metrics and per-image descriptive statistics. Macro metrics
  average images equally. Pooled metrics combine TP/FP/FN across the split.
  Instance matches use maximum-total-IoU one-to-one assignment with
  acceptance at IoU ≥ 0.50. Foreground metrics collapse instance IDs and
  therefore cannot detect splits or merges on their own.
- `overlays/` contains the highest-F1 field and deterministic example crops,
  when present. Cyan outlines the manual reference and magenta outlines
  detections. Miss and false-positive examples use isolated objects with
  zero overlap. Merge and split examples use multiple overlaps covering at
  least 10% of the corresponding reference objects. The report records IDs
  and crop coordinates. Failure categories describe disagreements with the
  reference. The examples never enter metric or parameter selection.
- `measurements/exploratory/` contains the original LabLens measurement run
  and the prediction TIFFs used for scoring. Paste that specific run folder
  into **Batch Analytics**. It imports each Hoechst field as an image–marker
  row and preserves object measurements. Pixel area and intensity values
  retain their regular meanings. Physical density and specimen tables are
  left unavailable when XY calibration and a specimen manifest are absent.
  Reference-based metrics stay in the separate benchmark CSV.

## Interpretation

### Recorded run on 2026-11-16

| Metric | Value |
| --- | ---: |
| Official test fields | 50 |
| Macro instance precision / recall / F1 at IoU ≥ 0.50 | 0.767 / 0.830 / 0.795 |
| Pooled instance precision / recall / F1 | 0.780 / 0.840 / 0.809 |
| Median per-image F1 (range) | 0.814 (0.323–0.880) |
| Mean absolute count error / signed error per image | 10.72 / +8.88 |
| Macro foreground Dice / IoU | 0.950 / 0.906 |
| Reference / predicted instances | 5,720 / 6,164 |
| Pooled TP / FP / FN | 4,807 / 1,357 / 913 |

The run produced an example for every requested error category. In
`IXMtest_A09_s1`, a relatively dim annotated nucleus was missed, one prediction
overlapped two reference instances, and one reference was divided by an
internal watershed boundary. The zero-overlap false-positive example in
`IXMtest_A22_s8` is at the image border. That label is false positive
relative to the published annotation. The image alone cannot establish the
structure's biological identity.

This is an operational benchmark of a classical method on a public cultured
cell dataset. Hoechst-labeled U2OS fields differ from DAPI-stained mouse brain
in sample preparation, tissue architecture, imaging protocol, background
and object density. These scores cannot establish lab accuracy or independent
animal-level performance. No pretrained model is involved, so the BBBC038
pretraining overlap question is outside this fixed CPU evaluation.
