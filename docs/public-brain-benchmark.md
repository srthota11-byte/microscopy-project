# Public brain fluorescence comparison

## Imported data

FNC v2 green is cFOS staining of active neuronal nuclei in mouse brain sections,
acquired with a Nikon Eclipse 80i widefield fluorescence microscope. It is not
DAPI, Iba1, CD68 or MC1, and is not confocal. Source: Clissa et al., Scientific
Data 11, 184 (2024), https://doi.org/10.1038/s41597-024-03005-9; official data
https://amsacta.unibo.it/id/eprint/7347/ (CC BY 4.0).

The 1,334,225,455-byte green ZIP downloaded on 2026-11-06 matched SHA256
`7760c3c55d236c17f2225a0a63e8e61a86c93d0645c7188bbe9652f22f520517`.
The expected hash is independently listed in the torch-em FNC loader linked in
`configs/fnc-green.json`.

The import audited 282 labeled images: 212 trainval and 70 test. It explicitly
excludes `green/trainval/images/128.png`, which is referenced by annotations but
absent from the archive. Unlabeled images are not used as negative references.
Native image size is 1200 by 1600. Inputs use the PNG green channel at its native
resolution, not an RGB composite or resized image. These are 8-bit public PNGs,
not the lab's native 12-bit confocal intensities.

COCO files store one record per image with a list of cell polygons. Each author
polygon becomes one instance ID. Touching cells are not merged by connected
components. In a polygon overlap the earlier listed cell owns the pixels; the
import records overlap area (zero across this collection). The supplied binary
mask remains separate because it can differ slightly from the polygon union.
Source hashes, split, dimensions, reference counts and exclusions are recorded in
`data/fnc-v2/manifest.json`. Do not edit this manifest after running evaluation.

## First fixed comparison, 2026-11-06

Twelve published test images were selected by sorting SHA256 of
`fnc-v1-seed42:<sample_id>`. Selection does not use counts, image appearance,
reference areas or model performance. All models use identical full-image source
pixels. There was no fitting, parameter sweep or adjustment after inspecting test
scores. Published trainval data remain available for later model development.

| Method | Macro object F1 | Pooled object F1 | Mean absolute count error / image |
|---|---:|---:|---:|
| Fixed watershed | 0.0747 | 0.0307 | 557.5 |
| Pretrained StarDist | 0.3486 | 0.3968 | 54.67 |
| Pretrained Cellpose-SAM v2 | 0.5359 | 0.6267 | 20.83 |

Matching requires one-to-one instance IoU >= 0.50. Macro F1 averages per-image
F1; pooled F1 sums object TP/FP/FN across images. These are not percentages of
pixels classified correctly. Scores use full images, whereas overlay figures
show a fixed central 384x384 crop for readability.

There are 234 author reference objects in the selected images. Watershed predicts
6,924, StarDist 890, and Cellpose 484. Cellpose is the strongest candidate on this
subset, but still returns many extra objects relative to the reference: pooled
precision 0.465 and recall 0.962. A nuclei model may outline dim nuclear-looking
signals that are outside the author's cFOS-positive target definition. Counts
alone cannot establish correctness, and neither model is ready to serve as a
validated automated lab measurement from this result.

Artifacts:

- `results/public-fnc-green-2026-11-06-v2/summary.json`
- `results/public-fnc-green-2026-11-06-v2/per-image.csv`
- `results/public-fnc-green-2026-11-06-v2/selection.json`
- Per-image native TIFF, author polygon labels, original binary reference,
  model prediction TIFFs, and fixed central-crop comparison PNG.
- `cellpose-environment.json`: model weight hash, package versions, actual device,
  settings and per-image runtime; `cellpose.log`: download/inference log.
- `cellpose-freeze.txt`: full resolved optional environment; and
  `stardist-provenance-audit.json`: post-run cached StarDist weight hash,
  TensorFlow version, archive hash and completed summary hash. Future runner
  invocations include StarDist environment identity directly in the summary.

Cellpose 4.2.1.1 / PyTorch 2.7.1 / torchvision 0.22.1 ran `cpsam_v2` on the RTX
3060. Steady-state inference was approximately three seconds per 1200x1600 image,
excluding model loading and download. StarDist 0.9.2 ran `2D_versatile_fluo` on CPU
to keep GPU memory available for the isolated Cellpose worker. The original app
environment and lab detector defaults were not changed by the experiment.

## Reproduce in WSL from the worktree

Download `green.zip` from the registered official URL into `data/fnc-v2/` using
an HTTP client. To extract and prepare a fresh dataset root:

```bash
uv run python -m microscopy_benchmark.public_data \
  --archive data/fnc-v2/green.zip --root data/fnc-v2 \
  --output data/fnc-v2/manifest.json
```

If `green/` is already extracted, omit `--archive`; use a new manifest filename.
Existing outputs are refused to avoid silently replacing evidence. The ZIP must
match the registered checksum; traversal paths and symlinks are rejected.

```bash
uv venv .venv-cellpose --python 3.11
uv pip install --python .venv-cellpose/bin/python -r requirements-cellpose.txt
uv run --locked --extra stardist python -m microscopy_benchmark.public_benchmark \
  --manifest data/fnc-v2/manifest.json --root data/fnc-v2 \
  --output results/new-public-comparison --split test --limit 12 \
  --cellpose-python .venv-cellpose/bin/python
```

Use `--models watershed stardist` to run without the optional Cellpose environment.
Model weights are downloaded on first use. The pinned worker packages and model
identity are recorded; the report additionally records the actual weight hash.
Input normalization is model-specific and its settings are included in the
report. Native source pixels and author labels are never overwritten.

## What the result establishes

This is a descriptive comparison on a small public mouse brain cFOS dataset.
Pretraining overlap has not been verified, and the published image split is not
certified animal-disjoint. It is not an independent generalization claim. It
does not establish DAPI detection accuracy, Iba1 morphology accuracy, CD68 puncta
accuracy, MC1 tau pathology accuracy, or performance on the lab's ND2 images.

Further tuning or fine-tuning must use development data, with any already viewed
test scores disclosed. In particular, fine-tuning a cFOS-positive detector should
not be presented as improving detection of all DAPI nuclei. The existing
BBBC039 nuclei benchmark remains a separate cultured-cell benchmark. No user or
assistant annotations were used in this experiment, and no model was fine-tuned.
