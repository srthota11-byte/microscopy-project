# Experimental AT8 foreground segmentation

The experiment uses cleared human inferior temporal gyrus fluorescence from
[BioImage Archive S-BIAD676](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD676).
The raw AT8 channels and the authors' Ilastik object-identity exports share the
same array dimensions. The per-donor object tables map object IDs to predicted
classes. The foreground includes incomplete, complete and filled circles.
The two noise classes are background. [Source methods](https://doi.org/10.1093/braincomms/fcad130)

| Role | Donors | Input regions |
| --- | --- | --- |
| Training | 2131, 2302 | 48 patches |
| Reserved comparison | 2399 | 24 patches |
| Mouse overlay review | 13 specimen prefixes | 26 full planes |

For each human donor, four spatially separated, seeded tangle-centered fields
and four paired lateral offsets provide three adjacent planes per field.
We extracted 50 × 50 pixel patches by byte range and verified that the
expected object IDs occurred at the selected coordinates. Sampling enriches
for tangles. Adjacent patches are correlated, and the comparison covers one
reserved donor. That donor was reserved for this model. The source study used
regions of each tissue stack to train the classifiers that generated its
masks.

The model is a small 2D U-Net trained for 350 steps with a fixed seed, paired
rotations and flips, and binary cross-entropy plus soft Dice loss. It uses
1st to 99.8th percentile scaling and a fixed 0.5 output threshold. The
baseline calls the app's default Otsu signal detector with a minimum
connected region of 16 pixels on the same inputs.

## Results

| Agreement with the reserved donor's masks | App threshold | Trained model |
| --- | ---: | ---: |
| Mean Dice across 24 patches | 0.395 | 0.695 |
| Mean Dice across 12 patches containing labeled signal | 0.707 | 0.473 |
| Empty reference patches with any predicted signal, out of 12 | 11 | 1 |

The trained model was more conservative on the public reference. It missed
all labeled signal in three positive patches. Keep the checkpoint experimental.

The [mouse planes](https://data.mendeley.com/datasets/5fxnnjn8vk/1) use AT8 in
channel 2, as identified from the OME metadata and staining methods. They
provide a visual transfer check. Trained foreground ranges from 0.3% to 80.3%
of a full mouse image, including background outside the tissue. Human comparison scores measure agreement
with software-generated labels. The mouse planes have no reference masks,
and lab accuracy is still open.

## Run from prepared inputs

The local run directory is `results/at8-pretraining-2026-11-09/`. It contains
the source extraction scripts, checksummed patch manifest, checkpoint, run
settings, predictions, comparison tables, and overlays. The project keeps
datasets and model artifacts outside Git.

```bash
run=results/at8-pretraining-2026-11-09
uv run python scripts/report_at8_experiment.py prepare-test "$run"
.venv-cellpose/bin/python scripts/at8_experiment_worker.py train "$run/at8-pretrained.pt" "$run/train"
.venv-cellpose/bin/python scripts/at8_experiment_worker.py predict "$run/at8-pretrained.pt" "$run/inference-inputs" --output "$run/predictions"
uv run python scripts/report_at8_experiment.py report "$run"
```
