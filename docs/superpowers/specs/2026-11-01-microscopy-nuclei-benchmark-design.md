# 2D Fluorescence Nuclei Benchmark: Design Specification

Date: 2026-11-01

## Purpose and scope

This project asks: How accurately can an existing segmentation model count nuclei in public fluorescence microscopy images compared with manual reference annotations, and under what image conditions does it fail?

Version 1 is limited to 2D, single-channel nuclei instance segmentation and counting. It compares a classical threshold-and-watershed baseline with a pretrained segmentation model. It does not train a new model, identify whole cells, diagnose disease, quantify tau, or claim a novel biological discovery.

The intended output is a reproducible portfolio study that a beginning Python user can understand and defend. Every reported result must come from an executable analysis artifact. Synthetic masks may be used only for tests and must never be reported as research evidence.

## Feasibility findings

The primary development and benchmark machine is an AMD Ryzen 5 7600X PC with approximately 32 GB of installed system memory and an NVIDIA GeForce RTX 3060 with 12 GB of VRAM. It runs Windows 11 Home build 26200 and WSL 3.0.3 with Ubuntu 26.04.1 LTS under WSL2. The Windows NVIDIA driver reports KMD 616.92 and CUDA UMD 13.4, and `nvidia-smi` sees the RTX 3060 from inside Ubuntu. WSL currently exposes approximately 15 GiB of RAM, 4 GiB of swap, and sufficient free Linux and Windows-backed disk space for the planned work.

The repository is at `C:\Users\srtho\Documents\Microscopy Project` on Windows and `/mnt/c/Users/srtho/Documents/Microscopy Project` inside WSL. Git and the project path are accessible from Ubuntu. The fresh Ubuntu installation provides system Python 3.14.4; Python 3.11 and `uv` are not yet installed. The project must use an isolated Python 3.11 environment and must not use the system Python 3.14 environment. Environment creation and package installation remain unverified setup work rather than completed feasibility findings.

The RTX 3060 PC running WSL2/Ubuntu is the primary environment for development and final benchmarking. The Apple M4 MacBook Air with 16 GB memory is an optional CPU portability and smoke-test environment, not a source of results to be merged into the primary benchmark. Final reported benchmark outputs must come from one fixed, recorded environment. Results measured on different machines, operating systems, processor types, or accelerator configurations must remain separate and must never be silently combined.

Host and WSL `nvidia-smi` output establishes hardware and driver visibility but does not prove that the project environment can use the GPU. GPU execution is verified only when the installed TensorFlow build in the isolated project environment returns at least one device from `tf.config.list_physical_devices('GPU')`. The exact proof command and its output must be saved with the environment provenance. If GPU setup fails, CPU execution remains supported and scientifically valid, but the fallback and its reason must be explicit in the configuration, result metadata, and report. CPU and GPU implementations can produce slight numerical differences, especially for predictions near normalization, probability, or NMS thresholds, so the frozen benchmark must use one execution mode throughout.

Downloaded data, model caches, isolated environments, and generated results will remain out of version control.

## Dataset choice and provenance

### Primary dataset: BBBC039v1

BBBC039v1 is the selected dataset because it closely matches the research question:

- 200 fields of U2OS nuclei imaged by fluorescence microscopy with Hoechst staining;
- a single DNA channel per field;
- 520 by 696 pixel, 16-bit TIFF images;
- about 23,000 manually annotated nucleus instances;
- reference masks encoded as distinct colors for touching instances;
- official training, validation, and test partitions;
- direct, account-free downloads from the Broad Institute; and
- a CC0 copyright waiver.

The authoritative source is <https://bbbc.broadinstitute.org/BBBC039>. The recommended dataset citation is the BBBC039 citation given on that page, together with Ljosa et al., Nature Methods (2012). The project will preserve the source URLs, retrieval date, archive sizes, HTTP metadata when available, and locally computed SHA-256 checksums in a provenance manifest.

The Broad page describes the masks as manually annotated but does not establish the annotators' credentials or an expert-consensus process. Documentation and UI text will therefore call them **manual reference annotations**, not expert annotations or unquestionable ground truth.

### Downloaded artifacts

The preparation command will fetch only from the official Broad host:

- `images.zip`
- `masks.zip`
- `metadata.zip`

Downloads will be streamed to temporary files, hashed, and atomically renamed only after archive validation. The first successful authoritative retrieval will establish the observed SHA-256 values recorded in the repository. Subsequent runs will require those hashes unless the user deliberately accepts a documented upstream change. Extraction will reject path traversal and unexpected layouts.

The dataset is not stored in Git. A small manifest of file paths, dimensions, data types, split membership, and checksums is stored as a generated result.

## Pretrained model choice and provenance

### Selected model: StarDist `2D_versatile_fluo`

StarDist is selected over current Cellpose models for the first version because its supplied model directly targets 2D, single-channel fluorescent nuclei; it has an Apple Silicon wheel for Python 3.11; its preprocessing and probability/NMS thresholds are straightforward to expose; and its published training source makes a useful overlap audit possible.

The implementation package is StarDist 0.9.2. The code and official model repository are BSD-3-Clause licensed. The model archive URL and SHA-256 registered by StarDist will be captured in provenance. The relevant sources are:

- <https://github.com/stardist/stardist>
- <https://github.com/stardist/stardist-models>
- <https://pypi.org/project/stardist/>

The project will use the pretrained model as supplied. It will not fine-tune it and will not imply that the user trained a model.

## Training-data overlap audit

StarDist documents `2D_versatile_fluo` as trained on an unspecified subset of the 2018 Data Science Bowl nuclei dataset, published as BBBC038. BBBC039 states that a fraction of its images also appear in BBBC038. This creates a material evaluation-leakage risk.

The project will download the official BBBC038 stage-1 training archive solely for overlap auditing. For every BBBC039 image, it will compare against BBBC038 using:

1. exact file SHA-256 where byte representations match;
2. hashes of decoded pixel arrays after lossless, dtype-preserving loading; and
3. a documented normalized-image similarity check to flag possible re-encoding or intensity scaling for manual review.

The overlap manifest will record the method and evidence for every match. It will never infer model membership solely from visual similarity.

The primary held-out estimate will use BBBC039 official-test images with no confirmed match to BBBC038. Sensitivity analyses will report the complete official test set and any confirmed-overlap subset separately. Because StarDist does not enumerate the exact DSB2018 images used to train the released weights, results will be described as an operational benchmark with a documented overlap audit, not proof of independent generalization.

If the non-overlap test cohort contains fewer than 10 images, its aggregate metrics will be labeled a small-cohort descriptive result rather than a stable performance estimate. The report will not replace it with a new post hoc split.

## Experimental design

### Split discipline

The official BBBC039 train, validation, and test lists are immutable inputs. Preparation will write a canonical split manifest containing image ID, official split, overlap status, and inclusion status. A reproducibility test will confirm that identical inputs generate byte-identical manifests.

Development and smoke testing may use training images. Parameter selection may inspect training and validation results only. Test labels will not be used to change preprocessing, thresholds, metrics, or failure categories.

Before the final test command runs, the selected configuration will be written to a frozen, checksummed benchmark configuration. Exploratory UI changes will be visually labeled and cannot overwrite frozen benchmark outputs.

### Classical baseline

The baseline will use interpretable operations from scikit-image:

1. robust intensity scaling for computation while retaining the unmodified source array;
2. global Otsu or local thresholding;
3. small-object cleanup and hole filling;
4. distance transform;
5. local-maxima markers; and
6. watershed separation into instances.

A declared validation grid will compare global Otsu and local thresholding, minimum object sizes of 16, 32, and 64 pixels, and watershed marker minimum distances of 3, 5, and 7 pixels. The selection objective is validation macro F1 at IoU 0.50; count MAE is a reported secondary criterion and a deterministic tie-breaker. All candidates and scores will be saved.

### StarDist pipeline

The model pipeline will load `2D_versatile_fluo`, normalize with explicit percentile values, and call instance prediction with explicit probability and NMS thresholds. The validation grid will compare normalization percentiles `(1, 99.8)`, `(0.5, 99.5)`, and `(2, 99.8)`, together with the pretrained probability threshold and values 0.10 below and above it, clipped to `[0, 1]`. NMS will remain at the pretrained default. The same selection objective and tie-breaker used for the baseline apply.

The original pixels are never overwritten. Normalized arrays are transient model inputs and their parameters are recorded.

## Image and mask handling

The scientific loader will use `tifffile` for TIFF and an explicit image library for PNG/JPEG display inputs. It will return the original array and metadata without rescaling or casting away precision.

Benchmark images must be exactly two-dimensional. Multi-page TIFF, Z stacks, time series, ambiguous OME dimensions, and arrays with unsupported axes will fail with an actionable error. Arbitrary RGB/RGBA uploads require an explicit channel selection; they will never be silently converted to grayscale. JPEG will be accepted for exploratory inspection with a lossy-format warning but is not eligible for the frozen scientific benchmark.

Reference masks will be decoded from BBBC039's color encoding into a two-dimensional integer label image with background 0 and consecutive positive instance IDs. Preparation will verify equal image/mask shapes, nonempty IDs where expected, and deterministic decoding.

## Evaluation definitions

### Counts

The reference and predicted counts are the numbers of positive instance labels. Per-image signed count error is `predicted - reference`. Aggregate count MAE is the arithmetic mean of the absolute per-image errors. Count bias is the arithmetic mean of signed per-image errors. Correlation, if shown, is descriptive only and is never called accuracy.

### Instance matching

For every reference/prediction pair, intersection-over-union (IoU) is intersection area divided by union area. A one-to-one assignment maximizing total IoU will be found with the Hungarian algorithm. Assigned pairs with IoU at least 0.50 are true positives. Unmatched predictions are false positives and unmatched references are false negatives.

Precision is `TP / (TP + FP)`, recall is `TP / (TP + FN)`, and F1 is `2TP / (2TP + FP + FN)`. When both masks contain no objects, all three values are 1. When exactly one mask is empty, all three values are 0. This convention will be tested and documented in exported metadata.

Metrics are computed per image. The primary aggregate is the unweighted macro mean across images, accompanied by the number of images and total reference/predicted objects. Pooled TP, FP, and FN and the resulting micro metrics will be reported separately and labeled as micro aggregation.

### Segmentation overlap

Binary foreground IoU is foreground intersection divided by foreground union. Binary Dice is twice the foreground intersection divided by the sum of foreground areas. Both are 1 when both foregrounds are empty. These metrics assess foreground coverage but not correct instance separation.

Mean matched IoU is the arithmetic mean IoU of true-positive pairs. It is undefined when there are no true-positive pairs and will be exported as missing, not zero. Aggregate summaries will report the number of contributing images. All overlap summaries use per-image macro means unless explicitly labeled otherwise.

### Confidence and exploratory condition analysis

The report will include per-image rows rather than only aggregate values. Primary aggregate metrics will include percentile-bootstrap 95% confidence intervals from 2,000 image-level resamples using random seed 39. These intervals describe sampling variability within this dataset and do not establish population-level generalization.

Predeclared image-condition descriptors will include robust contrast, high-percentile intensity, background estimate, reference-object density, median reference-object area, and a crowding proxy based on reference centroids. Error summaries by descriptor quartile and Spearman associations will be labeled exploratory quantitative analyses, not causal effects. Small groups and multiple comparisons will be disclosed.

## Failure analysis

Automated candidate flags will identify possible merges, splits, misses, and false positives from the match graph:

- merge candidate: one prediction overlaps multiple references;
- split candidate: multiple predictions overlap one reference;
- miss: an unmatched reference;
- false positive/debris candidate: an unmatched prediction.

These are algorithmic flags, not validated biological judgments. The report will select deterministic representative successes and failures based on metric ranks. The user will be asked to review a fixed set of 10 overlays for dim nuclei, debris, crowded regions, and whether merge/split labels are visually plausible. Until that review is completed, those categories will be labeled unverified and the qualitative evaluation incomplete.

## Software architecture

The maintainable package structure will be:

```text
src/microscopy_benchmark/
  data.py          # downloads, checksums, extraction, split/overlap manifests
  io.py            # strict image and reference-mask loading
  baseline.py      # threshold/watershed segmentation
  pretrained.py    # StarDist adapter
  matching.py      # one-to-one IoU matching
  metrics.py       # count, instance, and overlap metrics
  analysis.py      # frozen batch workflow and exports
  visualization.py # overlays and figures
  cli.py           # command-line entry points
app.py             # Streamlit inspection interface
configs/           # declared smoke and frozen benchmark configurations
scripts/           # thin reproducible entry points where useful
tests/             # focused scientific-correctness tests
notebooks/         # concise example notebook using package functions
docs/              # provenance, limitations, contribution log, summary
```

Core functions will operate on NumPy arrays and plain typed records, with file access at the edges. The baseline and StarDist adapters will expose the same `segment(image, config) -> label_image` contract. The evaluator will accept any two label images, making metric tests independent of model installation.

The CLI will provide discoverable commands for data preparation, overlap auditing, smoke analysis, validation selection, frozen test evaluation, and app launch. Commands will be idempotent where practical and will not silently overwrite frozen results.

## Streamlit interface

The local interface will support dataset examples and user-supplied 2D images. It will show:

- the original image with scientifically honest display scaling;
- reference overlay when available;
- baseline and StarDist overlays;
- reference and predicted counts;
- image-level metrics;
- downloadable measurements and integer labeled masks;
- the active configuration and whether it is exploratory or frozen; and
- “Research use only; not for clinical diagnosis.”

Exploratory controls will operate on copies and save to a separate export namespace. Frozen benchmark files will be read-only in the interface. Unsupported dimensions or ambiguous channels will be rejected before analysis.

## Outputs and reproducibility

The vertical slice will export one overlay, predicted label masks, and a measurements table for at least one real BBBC039 image. The completed workflow will produce:

- per-image CSV results;
- aggregate JSON/CSV summaries with definitions and denominators;
- split and overlap manifests;
- validation-search results and frozen configuration;
- success and failure figures;
- provenance and licensing notes;
- a concise example notebook;
- a README covering setup, quickstart, methods, measured results, limitations, and citations;
- a one-page research summary based only on measured outputs; and
- a contribution log distinguishing public data, pretrained tools, AI-assisted implementation, and human review.

Generated results will record the operating system and version, WSL and Linux kernel versions where applicable, CPU and GPU models, NVIDIA driver and reported CUDA versions, Python, TensorFlow, StarDist, and all other package versions, model identifier, execution mode, configuration hash, input manifest hash, and command used. GPU-tagged results must also include the saved TensorFlow device-discovery output. The final report will use results from one fixed environment and will label portability or smoke-test outputs from any other environment separately.

## Verification strategy

Unit tests will use hand-checkable label arrays for:

- exact matches, partial overlaps, unmatched objects, and IoU threshold boundaries;
- one-to-one matching under merge and split cases;
- empty/empty and one-sided-empty conventions;
- counts, signed error, MAE, and bias;
- binary Dice and IoU;
- 16-bit value preservation;
- grayscale, RGB channel-selection, stack, and ambiguous-dimension handling;
- deterministic color-mask decoding; and
- byte-reproducible split manifests.

Integration tests will prepare a small real-data subset, run both methods, reload exported masks and tables, and confirm that exported counts and metrics equal direct calculations. A CPU smoke command must pass before the wider benchmark. Before any benchmark is labeled GPU-accelerated, the project environment must run `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"` and record a nonempty GPU list together with the command output. The Streamlit display/export path will reuse the same analysis functions so displayed and downloadable measurements cannot diverge through separate implementations.

Verification will distinguish passed, failed, and unverified work. A final report will not claim completion while downloads, model execution, held-out evaluation, export consistency, or requested human overlay review remain unresolved.

## Error handling and safety

Network failures will include the URL, status or exception, partial-file disposition, and an exact retry command. Checksum failures will preserve evidence without promoting the file to the dataset directory. Model download failure will leave the classical pipeline usable and mark pretrained evaluation blocked.

No accounts, cloud deployment, paid APIs, credentials, clinical claims, or automatic upload of microscopy data are in scope. All processing is local.

## Delivery sequence

1. Initialize project metadata, environment, provenance notes, and scientific metric tests.
2. Implement secure BBBC039 download/preparation and strict image/mask loading.
3. Implement baseline, StarDist adapter, shared evaluation, and a real-image vertical slice.
4. Add overlap auditing and canonical manifests.
5. Tune on validation, freeze configuration, and run held-out evaluation.
6. Build failure figures and the Streamlit inspector from the same analysis functions.
7. Add the notebook, one-page summary, contribution log, and final verification report.

Polish and broad benchmarking follow the working vertical slice, not the reverse.
