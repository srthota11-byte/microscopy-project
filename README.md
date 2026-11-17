# LabLens

LabLens is a local research workspace for multichannel fluorescence microscopy.
It shows native optical sections, measures marker signal, and exports masks,
overlays, tables, and analysis settings. It was built for mouse-brain confocal
research and includes separate public-data benchmarks for segmentation and
cell-center detection.

## Run the CPU demo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open a
shell at the repository root. The locked environment supports Python 3.11 on
x86-64 Linux (including WSL on Windows) and Apple-silicon macOS. The demo uses
NumPy and classical watershed on the CPU.

```bash
uv sync --locked --no-dev
uv run --locked --no-dev python scripts/generate_demo.py data/demo/synthetic.ome.tif
uv run --locked --no-dev microscopy-benchmark app
```

The generator prints the absolute path to a small, uncompressed OME-TIFF with
two synthetic fluorescence channels and three Z planes. It refuses to overwrite
an existing file. Reuse the existing file on a second run.

1. Open [LabLens on localhost](http://127.0.0.1:8501). In **Multichannel confocal**,
   paste the printed path and click **Open files**.
2. Use the default panel with channel **0 (DAPI)** for nuclei and channel
   **1 (Iba1)** for signal regions. These names describe the simulated inputs.
   Set **Z** to **2** using the zero-based slider. Leave the nuclei method at
   **baseline** and the other settings at their defaults.
3. Click **Analyze selected plane**. The overlays should show two nuclei outlines
   and one signal region on Z 2. The signal region covers **96 pixels** or
   **24 µm²** at 0.5 µm per pixel on each axis.
4. Click **Export selected plane + QC bundle**, then **Download result ZIP**.
   The app also shows the saved run folder. Review the status, overlay, and
   tables before using downstream measurements.

For a repeatable export from the same synthetic plane without opening a browser:

```bash
uv run --locked --no-dev microscopy-benchmark analyze-multichannel \
  data/demo/synthetic.ome.tif --panel configs/panels/demo.json \
  --plane-policy index --z 2 --output results/demo-cli
```

### Read the export

| Output | What it contains |
| --- | --- |
| `status.json` | Run and per-image status. A complete selected-plane run has all local result files. |
| `provenance.json`, `image-0000/input.json` | Marker-to-channel mapping, detector and ROI settings, source path and checksum, calibration, and selected series, position, time, and Z. |
| `image-0000/image-summary.csv` | One row per assigned marker. Counts describe the labeled regions. Positive fraction is foreground pixels divided by analysis ROI pixels. |
| `image-0000/objects.csv` | One row per labeled region, with pixel coordinates, area, and intensity. Calibrated area is pixel count multiplied by X and Y spacing. Integrated intensity is the sum of original pixel values. Corrected intensity subtracts the configured background. |
| `image-0000/associations.csv` | 2D overlap measurements when a compartment marker is selected. The default demo leaves this setting unset. |
| `image-0000/qc.png`, `marker-*-labels.tif`, `marker-*-binary.tif` | Overlay for review, integer instance or region IDs with zero for background, and binary foreground masks. TIFFs are stored alongside the QC image. |

The demo generator uses only geometric shapes and constant intensities.
It contains no acquired microscopy data and can be shared separately from
the repository. Export provenance includes local paths, so review generated
bundles for machine-specific details before sharing them.

## Supported inputs and scope

- The multichannel workspace opens local Nikon ND2 and supported grayscale or
  axis-labeled TIFF/OME-TIFF layouts. Channel, time, position, series, and Z
  controls depend on the file. Some compressed TIFFs need optional codecs.
- **Upload** supports single-image TIFF, PNG, or JPEG for nuclei inspection.
  JPEG is for exploration. Set the channel explicitly for RGB images.
- Measurements apply to one native 2D plane. Maximum projections are for
  display. Signal regions can span several structures, and detected 2D overlap
  cannot establish uptake or 3D colocalization. The synthetic demo exercises
  the workflow. Lab detection accuracy remains unverified.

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

## Optional models and development

The CPU path installs no deep-learning frameworks. To add StarDist, install
the extra and reopen the app. Choose StarDist and explicitly load the weights
when needed. On Linux x86-64 with a supported NVIDIA setup, add `--extra cuda`
alongside `--extra stardist` for the TensorFlow CUDA packages.

```bash
uv sync --locked --no-dev --extra stardist
uv run --locked --no-dev --extra stardist microscopy-benchmark app
```

The opt-in DAPI/Iba1 comparison uses a separate
`.venv-cellpose` environment from `requirements-cellpose.txt` and the two
local checkpoints registered in `configs/`. See the experiment notes below
for their preparation. For real acquisitions, confirm channel assignments
from acquisition notes. Set `LABLENS_DATA_DIR` before launch if you want the
app to suggest ND2 paths from a folder you choose.

```bash
uv sync --locked
uv run --locked pytest -q -rs
uv run --locked ruff check .
```

GitHub Actions runs these CPU checks on Ubuntu. StarDist-specific tests that
exercise the optional packages are skipped in the default test environment.
Use `uv run --locked --extra stardist pytest -q` to include them. Jupyter is
available through `uv sync --locked --group notebooks`. Source images,
downloaded datasets, checkpoints, and generated results are stored locally
outside Git.

## Project notes

- [BBBC039 CPU nucleus segmentation benchmark](docs/bbbc039-baseline.md)
- [Batch Analytics and specimen reporting](docs/batch-analytics.md)
- [Local SQLite experiment registry](docs/experiment-registry.md)
- [Project roadmap](docs/roadmap.md)
- [Experimental AT8 pretraining and mouse overlay review](docs/at8-pretraining.md)
- [Local app and export workflow](docs/multichannel-interface.md)
- [Public brain fluorescence benchmark](docs/public-brain-benchmark.md)
- [DAPI adaptation and target-matched experiments](docs/target-matched-experiments.md)
- [Iba1 point-supervised experiment](docs/iba1-ordered-improvement.md)
- [Training data and label audit, including AT8 and HCAR2](docs/matched-label-sources.md)
