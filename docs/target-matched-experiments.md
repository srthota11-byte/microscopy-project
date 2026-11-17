# Target-matched DAPI adaptation and Iba1 counting

This workflow uses existing public labels. The user does not need to annotate
images. DAPI, Iba1, CD68 and MC1 are separate targets; this experiment addresses
DAPI nuclei segmentation and Iba1 cell locations/counts only.

## DAPI data and split

Source: CSRefiner v2, https://zenodo.org/records/17710903,
`Z96512T5.zip`, FFPE mouse brain DAPI. Official MD5
`74c2a6af44b21a66e5c389def32c8f5b` was verified before extraction. Archive SHA256,
byte size and source URL are recorded in `data/csrefiner/download.json`. Only
provided patch images/masks were extracted; expression matrices are unnecessary.

Twenty provided instance-labeled patches were reserved before training:

- 16 training patches, 1,037 labeled nuclei.
- Four validation patches, 393 labeled nuclei, selected by a stable hash of ID.
- Seven published test patches, with supplied binary foreground masks only.

Coordinates and decoded-pixel hashes were audited for overlap/duplicates across
partitions. None were present in this version. The split code removes overlapping
training crops if present. Source paths, bounds, reference types and hashes are
in `data/csrefiner/manifest.json`. These are patches of one tissue section, not
independent mice. The same-field, different-batch and confocal transfer questions
remain outside this dataset's evidence.

## Adaptation protocol

Pretrained Cellpose 4.2.1.1 `cpsam_v2`, PyTorch 2.7.1 and torchvision 0.22.1 run
in `.venv-cellpose`. Full-model adaptation uses a single fixed preset: 100 epochs,
batch size 1, AdamW learning rate 1e-5, weight decay .1, seed 42,
min_train_masks 1, native crop resolution and the library's default training
normalization/augmentation. Library internals also seed augmentation by epoch.
This is not a hyperparameter search. The final model is used; no checkpoint is
selected from held-out scores. GPU training fits the RTX 3060 without a reduced
model or frozen-backbone fallback.

The Cellpose API calls its monitoring argument `test_data`; the worker supplies
only the four validation patches there. The seven official test patches never
enter training/monitoring. Only the 16 training patches receive gradient updates.
The training log's `test_loss` therefore means validation loss, not official
test-set performance.

Cellpose evaluates monitoring loss only at epoch 0, 5 and multiples of 10. The
exported loss record represents unmeasured epochs as null and preserves the raw
array separately, so zero placeholders cannot be mistaken for perfect loss.
This reporting fix does not alter training or model weights.

Evaluation compares fixed watershed, pretrained StarDist, original Cellpose,
and the adapted Cellpose with unchanged inference settings (flow threshold .4,
cell probability threshold 0, min_size 15, normalize True, batch size 1).
Instance F1/count metrics apply to the four validation references. The official
test supports foreground Dice/IoU only. A connected-component transform of binary
test truth is not used to invent individual nucleus labels.

## Iba1 data and protocol

Source: https://github.com/tkataras/ACCT-Data-Repository, pinned revision
`567b4e2872e519506cc98b8562c0f6e871f8dbdc`. Downloaded files were checked against
their Git blob hashes and independently SHA256-hashed in `data/acct/download.json`.
The repository includes processed 10x fluorescence/deconvolution mouse cortex
images, not the lab's confocal ND2s.

The validation data provide ten human multipoint ROI files and 23 focal-plane
images. Each ROI is paired with the exact acquisition-name image for its primary
plane. Its other planes remain linked auxiliary images, not additional field
observations. All 1,380 human xy points were checked against the native 1280x733
image bounds. Source IDs, points, auxiliary planes and hashes are recorded in
`data/acct/manifest.json`.

The fixed comparison uses an original pretrained Cellpose model and a simple
soma-location baseline (DoG smoothing sigmas 2 and 8 pixels, peak separation 6
pixels, Otsu threshold on positive DoG response). DAPI-adapted weights are not
applied to Iba1. No ACCT labels are used to fit models or tune these settings.

Count MAE and bias are calculated once per field. Diagnostic point matching is
one-to-one and prioritizes the number of valid pairs before minimizing distance.
The primary radius is 16 pixels, with predeclared 8/24-pixel sensitivity results
in the CSV. These are pixel tolerances, not validated physical thresholds.
Cellpose points are mask centroids; they need not coincide exactly with a human
soma click, particularly for asymmetric cells. Human observers could consult
other focal planes, whereas this baseline evaluates the recorded primary plane.
These factors limit interpretation of point F1. The human points provide no
ground truth for process or cell-boundary quality.

## Commands (WSL, from the existing worktree)

Download the registered CSRefiner ZIP into `data/csrefiner/Z96512T5.zip` first.

```bash
uv run python scripts/fetch_target_data.py dapi --root data/csrefiner
uv run python scripts/fetch_target_data.py iba1 --root data/acct
uv run python -c 'from pathlib import Path; from microscopy_benchmark.target_data import prepare_acct; prepare_acct(Path("data/acct"), Path("data/acct/manifest.json"))'
.venv-cellpose/bin/python scripts/adapt_dapi.py \
  --root data/csrefiner --manifest data/csrefiner/manifest.json \
  --output results/new-dapi-adaptation
uv run --locked --extra stardist python -m microscopy_benchmark.target_evaluation \
  --root data/csrefiner --manifest data/csrefiner/manifest.json \
  --run results/new-dapi-adaptation --output results/new-dapi-evaluation
uv run python scripts/benchmark_iba1.py --root data/acct \
  --manifest data/acct/manifest.json --output results/new-iba1-benchmark \
  --cellpose-python .venv-cellpose/bin/python
```

Use fresh output paths. Existing manifests/reports are refused. Iba1's optional
`--prepare-only` freezes input selection/settings without inference, and
`--finish-prepared` completes that prepared run after the GPU is available.

## Scope

No lab defaults are changed. Model weights and experimental outputs remain local
and excluded from Git. Public reference agreement is distinct from biological
accuracy in the lab; pretraining overlap remains unknown. CD68 puncta and MC1 tau
do not become validated as a result of either experiment.

## Completed results — 2026-11-06

The fixed 100-epoch adaptation completed in 731.85 seconds. Reported peak CUDA
allocation was 8.52 GB (approximately 7.94 GiB). The final checkpoint SHA256 is
`0408b5490247534b60b07ebf0e52d21400670d3a68ccaa8eb27e00e65a79cb88`.
Its location and inference settings are registered in
`configs/dapi-csrefiner-experimental.json`; this is an experimental
candidate record, not an app-default change.

| DAPI method | Validation object F1, 4 patches | Validation count MAE | Test foreground Dice, 7 patches |
|---|---:|---:|---:|
| Fixed watershed | 0.3569 | 29.00 | 0.4791 |
| Pretrained StarDist | 0.4583 | 46.25 | 0.5787 |
| Original Cellpose-SAM v2 | 0.7615 | 31.75 | 0.8457 |
| Adapted Cellpose-SAM v2 | 0.8353 | 21.75 | 0.8654 |

Object matching uses IoU >= 0.50. These are macro averages over images. There
is no official-test object F1 because its reference is binary. Adaptation
improved the measured averages, but residual misses remain: validation macro
precision is .9225 and recall .7712. Four same-section validation patches are a
small development cohort, not proof of performance in the lab. No statistical
significance or independent-pretraining claim is made.

| Iba1 method | Human field total | Predicted total | Count MAE / field | Point F1 at 16 px |
|---|---:|---:|---:|---:|
| Fixed DoG soma peaks | 1,380 | 2,372 | 99.2 | 0.6568 |
| Original Cellpose-SAM v2 | 1,380 | 771 | 60.9 | 0.6808 |

Both Iba1 baselines need improvement. The peak detector overcounts every field;
Cellpose undercounts every field. Their similar point F1 does not erase the
count bias. No Iba1 model was trained, and no soma or process-boundary validation
is implied. All 8/16/24-pixel sensitivity rows are available without selecting
the most favorable radius.

Artifacts:

- `results/dapi-adaptation-2026-11-06/`: trained checkpoint, frozen experiment,
  original/adapted prediction TIFFs and loss records. The already-running worker
  predated the sparse-loss reporting fix; its completed `losses.json` was
  normalized afterward with the tested formatter, retaining the raw values.
  Model weights and segmentation scores were unchanged.
- `results/dapi-evaluation-2026-11-06/`: summary JSON, 44 image/model score rows,
  reference/input/prediction hashes and 11 comparison figures. Native source and
  author masks remain in their hashed dataset paths.
- `results/iba1-acct-2026-11-06/`: summary JSON, 60 field/model/radius rows,
  human/predicted-point overlays, predicted points and model/environment identity.

Verification: 147 tests passed; Ruff passed. Independent review checked actual
split/source/ROI integrity and found one reporting defect (unevaluated loss
placeholders), fixed with failing-then-passing regression tests. Model hash,
score-row totals and absence of test instance F1 were checked after execution.
Reloading the persisted checkpoint in a fresh Cellpose process reproduced one
reserved validation prediction exactly (`reload-check.json`).
