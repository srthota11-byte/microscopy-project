# Microscopy Analysis

A local research app for multichannel confocal fluorescence images of mouse
brain tissue, with a reproducible benchmark for evaluating segmentation and
cell-center detection on public reference data.

## What we built

- A **Streamlit lab workspace** that opens local ND2 and OME-TIFF files, shows
  channel and Z-stack previews, and measures selected native 2D planes. The app
  exports overlays, label images, measurement tables, and run settings.
- Configurable **DAPI, Iba1, CD68, MC1, AT8, and HCAR2** panels. CD68, MC1,
  AT8, and HCAR2 currently use exploratory signal measurements.
- An **optional trained-model comparison** that shows DAPI nucleus outlines
  alongside watershed and Iba1 cell centers alongside the original signal
  overlay. We ran the comparison on nine slices from three local ND2 stacks.
- A **public-data benchmark** that started with watershed and StarDist on
  BBBC039 and added a Cellpose-SAM comparison on FNC v2 brain fluorescence.
  It records dataset provenance, evaluation settings, and per-image results.

## Results and current status

| Marker | Public-data result |
| --- | --- |
| **DAPI** | Fine-tuning on CSRefiner increased same-section validation instance F1 from 0.761 to 0.835 and official test foreground Dice from 0.846 to 0.865. |
| **Iba1** | The point-supervised detector reached 0.829 point F1 on three ACCT evaluation fields from two mice, compared with 0.595 for default Cellpose and 0.718 for tuned Cellpose. The score uses a 16-pixel match radius. |
| **AT8** | An experimental model trained on human fluorescence missed all labeled signal in 3 of 12 positive patches from a reserved donor. The mouse overlays are exploratory. |
| **HCAR2** | The app can measure assigned HCAR2 signal. The source audit did not verify a downloadable set of rabbit anti-HCAR2 mouse-brain fluorescence images with matching labels. |

Lab detection accuracy remains unverified. The Iba1 model estimates centers
on individual planes. Supervised training for mouse-brain AT8 and HCAR2
requires images paired with existing reference labels.

## Run locally

From the repository on Linux or Windows Subsystem for Linux (WSL), with
[uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync --locked
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open [localhost:8501](http://localhost:8501), choose **Multichannel confocal**,
and open a local image. Assign channels from the acquisition notes before
analyzing a plane. The opt-in trained comparison requires the local
`.venv-cellpose` environment and the two checkpoints recorded in `configs/`.
The GitHub repository contains code, configurations, tests, and documentation.
Source images, downloaded datasets, checkpoints, and generated results are
stored separately.

## Project notes

- [Project roadmap](docs/roadmap.md)
- [Experimental AT8 pretraining and mouse overlay review](docs/at8-pretraining.md)
- [Local app and export workflow](docs/multichannel-interface.md)
- [Public brain fluorescence benchmark](docs/public-brain-benchmark.md)
- [DAPI adaptation and target-matched experiments](docs/target-matched-experiments.md)
- [Iba1 point-supervised experiment](docs/iba1-ordered-improvement.md)
- [Training data and label audit, including AT8 and HCAR2](docs/matched-label-sources.md)
