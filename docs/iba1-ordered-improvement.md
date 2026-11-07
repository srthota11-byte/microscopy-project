# Ordered Iba1 counting improvement

Completed 2026-11-06 using existing ACCT human point labels. No user/assistant
annotation or artificial cell-boundary reference was used. This addresses cell
locations and counts; it does not validate microglial morphology.

## Frozen animal split

Mouse identities were extracted from field names and hash-sorted with
`sha256('iba1-42:'+mouse_id)`. The split was saved before grid inference/training:

| Cohort | Mouse IDs | Fields | Human points |
|---|---|---:|---:|
| Training | 426, 428, 442 | 4 | 625 |
| Development | 462 | 3 | 374 |
| Evaluation | 443, 460 | 3 | 381 |

All fields and auxiliary focal planes of a mouse remain together. Primary
planes pair exactly with the human ROI acquisition names. Input/ROI hashes and
point coordinates are verified against the existing manifest and actual ROIs.
This is animal-separated development evaluation, not a fresh independent test:
earlier default-model results for all ten fields were already inspected. The
dataset also differs from the lab's confocal ND2s.

## Step 1: Cellpose settings

Six fixed configurations tested flow thresholds .4/.8 crossed with cell-score
thresholds 0/-1/-2, keeping normalization, min_size15 and model weights unchanged.
Only development fields entered selection. Primary selection was macro point F1
with a fixed16-pixel matching radius, then count MAE, then stable configuration
ID. Both configurations had to cover identical development fields.

Selected settings: `flow_threshold=.8`, `cellprob_threshold=-1`. Development F1
improved from .7913 at default settings to .8599, and count MAE from38.33 to9.67.
The alternative score threshold -2 had lower count MAE5.0 but slightly worse
location F1. It was not
chosen simply for producing a more similar total count.

Settings documentation:
https://cellpose.readthedocs.io/en/latest/settings.html.

## Step 2: Train from human points

The point detector adapts ImageNet-pretrained ResNet18 features with a small
multiscale center-heatmap head. Existing training clicks generate Gaussian center
targets, sigma3pixels. These targets are spatial supervision, not cell masks.
Training receives only the four fields/625 points from the three training mice;
development/evaluation labels are absent from the worker job.

One fixed preset:1000steps,batch4,AdamWlr1e-4,weight_decay1e-4,seed42,cosine LR
schedule. Augmentation uses paired flips/90degree rotations and random256pixel
crops,70% centered near a labeled cell and30% uniformly sampled. Gain/gamma
.8-1.2 affects images only. Full-image1/99percentile normalization precedes crops,
then grayscale is repeated to RGB and ImageNet mean/std applied. No checkpoint
selection; the final model is used. Training took26.16seconds on the RTX3060.

Tiled inference uses256pixel tiles,stride192,positive Hann blending weights and
edge padding for small inputs. Tests verify native output shape and full image
coverage. The persisted checkpoint is reloaded into a fresh model for inference.
Development chooses a peak-score threshold from .1/.2/.3/.4/.5; threshold.2 won
with F1.9033,countMAE3.33. Peak separation stays6pixels. Choices are frozen before
evaluation scoring.

Pretrained encoder: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html.
Gaussian focal-loss reference: https://github.com/xingyizhou/CenterNet/blob/master/src/lib/models/losses.py.
The implementation is a compact point-localization experiment, not a claim to
reproduce the complete CenterNet architecture or published benchmark results.

## Step 3: Animal-separated evaluation

Same three primary-plane fields,381 human reference points, for every method:

| Method | Predicted total | Count MAE / field | Point F1 at16px | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Default Cellpose | 174 | 69.0 | .5948 | .9751 | .4380 |
| Development-tuned Cellpose | 303 | 26.0 | .7183 | .8187 | .6420 |
| Trained point detector | 333 | 16.0 | .8291 | .8974 | .7735 |

All methods undercount each evaluation field.333vs381 is a net count difference,
not exactly48 missed cells: spatial matching separately measures false positives
and false negatives. Point matching is one-to-one, cardinality first, distance
second. Macro-field F1 is shown above; mean-per-mouse F1 is .6067,.7351,.8333,
respectively. Only two evaluation mice are represented; no significance claim.

Fixed sensitivity radii8/16/24pixels produced macro F1:

| Method | 8px | 16px | 24px |
|---|---:|---:|---:|
| Default Cellpose | .582 | .595 | .595 |
| Tuned Cellpose | .698 | .718 | .721 |
| Point detector | .796 | .829 | .835 |

Radii were not optimized on evaluation data. They are pixel distances, not
validated physical tolerances. Cellpose points are mask centroids; human soma
clicks may differ from those centers. Observers could consult auxiliary planes,
but these comparisons use only the recorded primary planes.

## Artifacts and reproduction

All artifacts are under `results/iba1-improvement-2026-11-06/`: frozen dataset and
inference jobs; Cellpose development grid and frozen selection; point model,
training metadata/losses and heatmaps; point threshold selection; `report/`
summary JSON,27field/model/radius rows, predicted points and comparison overlays.
Training target arrays are checked against the actual source human clicks.

The experimental candidate is registered in
`configs/iba1-point-experimental.json`. Checkpoint SHA256:
`f3bb9ee34fba109c0c6f76d6868682fb4c178b845d7c55ba7b1baca2cfcb9fdd`.

Run commands in WSL from the existing feature worktree, using a fresh experiment
directory when reproducing:

```bash
uv run python -m microscopy_benchmark.iba1_experiment prepare \
  --root data/acct --output results/new-iba1-experiment
.venv-cellpose/bin/python scripts/tune_iba1_cellpose.py \
  --experiment results/new-iba1-experiment --phase development
uv run python -m microscopy_benchmark.iba1_experiment select-cellpose \
  --root data/acct --output results/new-iba1-experiment
.venv-cellpose/bin/python scripts/train_iba1_points.py \
  --experiment results/new-iba1-experiment
uv run python -m microscopy_benchmark.iba1_experiment select-points \
  --root data/acct --output results/new-iba1-experiment
.venv-cellpose/bin/python scripts/tune_iba1_cellpose.py \
  --experiment results/new-iba1-experiment --phase evaluation
uv run python -m microscopy_benchmark.iba1_experiment report \
  --root data/acct --output results/new-iba1-experiment
```

Public source/annotation provenance is documented in `matched-label-sources.md`
and `target-matched-experiments.md`. Model/encoder hashes, exact worker versions,
job hashes and frozen selections accompany the outputs. No lab detector defaults
or UI inference controls were changed by this experiment. More unseen mice and
confocal data are needed to establish transfer; outlines require boundary labels.

Verification:153 main-environment tests passed; three isolated network/loss/tile
tests passed; Ruff passed. Fresh independent review found no important defects
and verified saved job/input/weight hashes, cohort isolation and selection
settings. Cellpose pretraining overlap has not been audited. These results are
not a substitute for independent mouse/confocal validation.
