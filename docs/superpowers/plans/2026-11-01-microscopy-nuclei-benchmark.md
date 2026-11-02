# 2D Fluorescence Nuclei Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible Python 3.11 workflow that prepares BBBC039v1, compares threshold-and-watershed with pretrained StarDist `2D_versatile_fluo`, evaluates instance counts and masks, preserves frozen-test discipline, and provides a local Streamlit inspector.

**Architecture:** A small `src` package keeps strict image I/O, data provenance, segmentation adapters, matching, metrics, analysis, and visualization separate. Typed configuration and manifest records connect those modules; the Typer CLI and Streamlit app call the same package functions. All measured outputs are immutable run directories keyed by configuration and input-manifest hashes.

**Tech Stack:** Python 3.11, `uv`, NumPy, SciPy, scikit-image, tifffile, Pillow/imageio, pandas, Pydantic, Typer, TensorFlow with WSL2 CUDA support, StarDist 0.9.2, Matplotlib, Streamlit, pytest, Ruff, and Jupyter.

**Spec:** `docs/superpowers/specs/2026-11-01-microscopy-nuclei-benchmark-design.md`

## Global Constraints

- Run development and final benchmarking primarily in Ubuntu 26.04.1 LTS under WSL2 on the RTX 3060 PC; use the M4 Mac only for optional CPU portability smoke tests.
- Use an isolated CPython 3.11 environment; never use Ubuntu system Python 3.14 for this project.
- Pin StarDist to `0.9.2` and use the supplied `2D_versatile_fluo` model without training or fine-tuning.
- Version 1 covers only 2D single-channel nuclei instance segmentation and counting on BBBC039v1, with threshold-and-watershed and pretrained StarDist.
- Preserve the official BBBC039 train, validation, and test split; never use test labels to change preprocessing, thresholds, metrics, or failure categories.
- Call BBBC039 labels “manual reference annotations,” not expert annotations or unquestionable ground truth.
- Treat BBBC038 overlap as a material leakage risk and keep confirmed-overlap, non-overlap, and complete-test results separate.
- Verify GPU execution only with a nonempty result from `tf.config.list_physical_devices('GPU')` inside the locked project environment; `nvidia-smi` alone is insufficient.
- Keep CPU execution valid, but record any fallback explicitly and never combine CPU and GPU measurements or measurements from different machines.
- Do not commit downloaded data, model caches, `.venv`, or generated results.
- Do not claim independent generalization, biological discovery, diagnostic capability, or completed qualitative review without the required evidence.

## Review Focus

- Interrupted, corrupt, or upstream-changed archives must never replace an accepted download; Task 4 tests temporary-file cleanup, ZIP validation, and checksum mismatch behavior.
- Multi-page TIFFs, stacks, ambiguous OME axes, and RGB/RGBA inputs without explicit channel selection must fail before analysis; Task 2 tests each case.
- Empty masks, sparse/nonconsecutive labels, IoU exactly `0.50`, and merge/split graphs must follow the declared conventions; Task 3 pins each boundary.
- Test-set access and frozen-output overwrite attempts must fail deterministically; Task 8 tests split gates, configuration hashes, and immutable run directories.
- GPU/CPU provenance and predictions near probability or NMS thresholds must not be mixed silently; Tasks 6 and 9 test execution-mode evidence and run compatibility checks.

---

## Planned File Map

- `pyproject.toml`, `.python-version`, `uv.lock`: Python 3.11 project metadata and exact dependency lock.
- `src/microscopy_benchmark/config.py`: validated TOML configuration models and canonical hashing.
- `src/microscopy_benchmark/provenance.py`: environment, package, command, model, and input provenance.
- `src/microscopy_benchmark/io.py`: strict scientific image loading and BBBC039 color-mask decoding.
- `src/microscopy_benchmark/data.py`: atomic downloads, safe extraction, checksums, and canonical manifests.
- `src/microscopy_benchmark/matching.py`: pairwise instance IoU and Hungarian one-to-one assignment.
- `src/microscopy_benchmark/metrics.py`: per-image count, instance, and foreground metrics plus aggregation.
- `src/microscopy_benchmark/baseline.py`: threshold-and-watershed adapter.
- `src/microscopy_benchmark/pretrained.py`: StarDist adapter, model provenance, and TensorFlow device proof.
- `src/microscopy_benchmark/overlap.py`: BBBC039/BBBC038 exact and normalized overlap audit.
- `src/microscopy_benchmark/analysis.py`: validation search, freezing, batch evaluation, bootstrap summaries, and exports.
- `src/microscopy_benchmark/visualization.py`: overlays, condition descriptors, and deterministic review figures.
- `src/microscopy_benchmark/cli.py`: reproducible Typer commands; no scientific logic.
- `app.py`: local Streamlit inspector using package APIs.
- `configs/*.toml`: smoke, search-grid, selected, and frozen configurations.
- `tests/`: unit and integration tests mirroring package modules.
- `docs/`, `notebooks/`: provenance, methods, limitations, contribution log, research summary, and example use.

### Task 1: Reproducible Environment, Package Scaffold, and Provenance

**Files:**
- Create: `.python-version`
- Create: `.gitignore`
- Create: `pyproject.toml`
- Create: `uv.lock`
- Create: `src/microscopy_benchmark/__init__.py`
- Create: `src/microscopy_benchmark/provenance.py`
- Create: `src/microscopy_benchmark/cli.py`
- Create: `tests/test_provenance.py`
- Modify: `README.md` if it exists; otherwise create it

**Interfaces:**
- Consumes: WSL2 host facts recorded in the approved specification.
- Produces: `capture_environment(execution_mode: Literal["cpu", "gpu"]) -> dict[str, object]`, `write_json_atomic(path: Path, payload: Mapping[str, object]) -> None`, and the `microscopy-benchmark` CLI entry point.

- [ ] **Step 1: Install pinned `uv` and create the Python 3.11 environment metadata**

  Use the official installer for `uv 0.13.6`, set `.python-version` to `3.11`, and initialize a `src`-layout project with `requires-python = ">=3.11,<3.12"`. Do not alter `/usr/bin/python3`.

- [ ] **Step 2: Declare and lock dependencies**

  Pin `stardist==0.9.2` and `tensorflow[and-cuda]==2.21.0`; declare the remaining stack from the plan header with bounded direct requirements and use `uv lock` for exact transitive versions. Add pytest, pytest-cov, Ruff, and Jupyter as development dependencies.

- [ ] **Step 3: Verify the locked compatibility baseline**

  Run: `uv run python -c "import sys, tensorflow, stardist; print(sys.version); print(tensorflow.__version__); print(stardist.__version__)"`
  Expected: Python `3.11.x`, TensorFlow `2.21.0`, and StarDist `0.9.2`, with no import error.

- [ ] **Step 4: Write failing provenance tests**

  Add `test_capture_environment_records_required_versions`, `test_gpu_mode_requires_nonempty_tensorflow_gpu_list`, and `test_write_json_atomic_leaves_no_partial_file`; assert keys for OS, WSL/kernel, CPU, GPU, driver/CUDA report, Python, TensorFlow, StarDist, complete package freeze, execution mode, command, and UTC timestamp.

- [ ] **Step 5: Run the provenance tests and confirm failure**

  Run: `uv run pytest tests/test_provenance.py -v`
  Expected: FAIL because the provenance functions do not exist.

- [ ] **Step 6: Implement atomic JSON and environment capture**

  Implement the produced interfaces in `provenance.py`; collect package versions from installed distributions and obtain GPU evidence from TensorFlow rather than parsing only `nvidia-smi`.

- [ ] **Step 7: Add the CLI shell and ignore generated state**

  Expose `microscopy-benchmark --help`; ignore `.venv/`, `data/`, `results/`, model caches, notebook checkpoints, and Python caches.

- [ ] **Step 8: Run quality checks**

  Run: `uv run pytest tests/test_provenance.py -v && uv run ruff check .`
  Expected: all tests PASS and Ruff reports no errors.

- [ ] **Step 9: Commit**

  ```bash
  git add .python-version .gitignore pyproject.toml uv.lock README.md src tests/test_provenance.py
  git commit -m "build: establish reproducible Python 3.11 environment"
  ```

### Task 2: Strict Image and Manual-Reference Loading

**Files:**
- Create: `src/microscopy_benchmark/io.py`
- Create: `tests/test_io.py`
- Create: `tests/fixtures/README.md`

**Interfaces:**
- Consumes: `write_json_atomic` only for optional fixture metadata.
- Produces: `LoadedImage(array: np.ndarray, metadata: Mapping[str, object])`, `load_image(path: Path, *, channel: int | None = None, benchmark: bool = False) -> LoadedImage`, and `decode_bbbc039_mask(path: Path) -> np.ndarray`.

- [ ] **Step 1: Write failing loader tests**

  Add hand-built fixture tests for 16-bit preservation, 2D TIFF success, multi-page TIFF rejection, Z/time/ambiguous axes rejection, RGB/RGBA rejection without `channel`, explicit channel extraction, JPEG exploratory warning, JPEG benchmark rejection, unequal dimensions, and deterministic consecutive label IDs from BBBC039 color masks.

- [ ] **Step 2: Run the loader tests and confirm failure**

  Run: `uv run pytest tests/test_io.py -v`
  Expected: FAIL because `microscopy_benchmark.io` does not exist.

- [ ] **Step 3: Implement strict scientific loading**

  Use `tifffile` for TIFF and Pillow/imageio for PNG/JPEG; return original values and dtype, reject unsupported axes before squeezing, and include source format, shape, dtype, and selected channel in metadata.

- [ ] **Step 4: Implement BBBC039 mask decoding**

  Map each unique non-background RGB triplet to a consecutive positive integer in lexicographic color order, keep background `0`, and reject image/mask shape mismatches at the dataset-record boundary.

- [ ] **Step 5: Run loader tests**

  Run: `uv run pytest tests/test_io.py -v`
  Expected: all tests PASS.

- [ ] **Step 6: Commit**

  ```bash
  git add src/microscopy_benchmark/io.py tests/test_io.py tests/fixtures/README.md
  git commit -m "feat: add strict microscopy image and mask loading"
  ```

### Task 3: Instance Matching and Scientific Metrics

**Files:**
- Create: `src/microscopy_benchmark/matching.py`
- Create: `src/microscopy_benchmark/metrics.py`
- Create: `tests/test_matching.py`
- Create: `tests/test_metrics.py`

**Interfaces:**
- Consumes: two 2D integer label arrays.
- Produces: `MatchResult(pairs, pair_ious, tp, fp, fn, unmatched_reference, unmatched_prediction)`, `match_instances(reference: np.ndarray, prediction: np.ndarray, *, iou_threshold: float = 0.50) -> MatchResult`, `evaluate_image(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float | int | None]`, and `aggregate_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, object]`.

- [ ] **Step 1: Write failing matching tests**

  Test exact matches, partial overlap, unmatched objects, IoU exactly `0.50`, maximum-total-IoU Hungarian assignment, sparse label IDs, merge graphs, split graphs, and one-sided empty masks.

- [ ] **Step 2: Write failing metric tests**

  Assert reference/predicted counts, signed error, MAE, bias, precision/recall/F1 empty conventions, binary IoU/Dice empty conventions, missing mean matched IoU when no true positives exist, macro aggregation, separately labeled micro aggregation, and contributing-image denominators.

- [ ] **Step 3: Run metric tests and confirm failure**

  Run: `uv run pytest tests/test_matching.py tests/test_metrics.py -v`
  Expected: FAIL because matching and metric modules do not exist.

- [ ] **Step 4: Implement pairwise IoU and Hungarian matching**

  Build intersections with label contingency counts, compute unions without dense `max_label × max_label` allocation, maximize total IoU with `scipy.optimize.linear_sum_assignment`, and apply the inclusive `>= 0.50` true-positive threshold after assignment.

- [ ] **Step 5: Implement per-image and aggregate metrics**

  Keep all primary aggregates as unweighted image-level macro means and export pooled TP/FP/FN metrics only under explicit `micro_*` names.

- [ ] **Step 6: Run metric tests**

  Run: `uv run pytest tests/test_matching.py tests/test_metrics.py -v`
  Expected: all tests PASS.

- [ ] **Step 7: Commit**

  ```bash
  git add src/microscopy_benchmark/matching.py src/microscopy_benchmark/metrics.py tests/test_matching.py tests/test_metrics.py
  git commit -m "feat: implement instance matching and evaluation metrics"
  ```

### Task 4: Secure BBBC039 Preparation and Canonical Splits

**Files:**
- Create: `src/microscopy_benchmark/data.py`
- Create: `tests/test_data.py`
- Create: `configs/data_sources.toml`
- Create: `docs/data-provenance.md`
- Modify: `src/microscopy_benchmark/cli.py`

**Interfaces:**
- Consumes: `load_image`, `decode_bbbc039_mask`, and `write_json_atomic`.
- Produces: `DownloadSpec(name, url, expected_sha256)`, `download_atomic(spec: DownloadSpec, destination: Path) -> Path`, `safe_extract_zip(archive: Path, destination: Path) -> list[Path]`, `build_bbbc039_manifest(root: Path) -> list[dict[str, object]]`, and CLI command `prepare-bbbc039`.

- [ ] **Step 1: Write failing secure-download tests**

  Use a local HTTP fixture to test streaming to `.partial`, HTTP failure diagnostics, checksum mismatch quarantine, invalid ZIP rejection, path-traversal rejection, unexpected layout rejection, and atomic promotion only after validation.

- [ ] **Step 2: Write failing split-manifest tests**

  Test exact official split membership, duplicate/missing IDs, image/mask shape checks, nonempty expected labels, canonical row order, per-file SHA-256, and byte-identical manifest output from identical inputs.

- [ ] **Step 3: Run data tests and confirm failure**

  Run: `uv run pytest tests/test_data.py -v`
  Expected: FAIL because data preparation is not implemented.

- [ ] **Step 4: Define authoritative BBBC039 sources**

  Record only `https://data.broadinstitute.org/bbbc/BBBC039/images.zip`, `masks.zip`, and `metadata.zip`, plus source page, CC0 status, retrieval metadata fields, and initially unaccepted checksums. The first successful verified retrieval writes observed hashes for explicit human review before they become required values.

- [ ] **Step 5: Implement download and extraction primitives**

  Preserve failed partial evidence outside the accepted artifact path, include URL/status/retry command in errors, reject archive members outside the destination, and never overwrite an accepted archive with different bytes.

- [ ] **Step 6: Implement canonical BBBC039 manifest generation**

  Include image ID, official split, paths, dimensions, dtypes, checksums, reference count, `overlap_status="not_audited"`, and `inclusion_status="pending_overlap_audit"`; serialize with stable ordering and normalized newlines.

- [ ] **Step 7: Add `prepare-bbbc039` CLI wiring**

  Make reruns idempotent when hashes and extraction layout match; require an explicit acceptance flag for a documented upstream checksum change.

- [ ] **Step 8: Run data tests**

  Run: `uv run pytest tests/test_data.py -v`
  Expected: all tests PASS without network access.

- [ ] **Step 9: Commit**

  ```bash
  git add configs/data_sources.toml docs/data-provenance.md src/microscopy_benchmark/data.py src/microscopy_benchmark/cli.py tests/test_data.py
  git commit -m "feat: add secure BBBC039 preparation"
  ```

### Task 5: Threshold-and-Watershed Baseline

**Files:**
- Create: `src/microscopy_benchmark/config.py`
- Create: `src/microscopy_benchmark/baseline.py`
- Create: `tests/test_config.py`
- Create: `tests/test_baseline.py`
- Create: `configs/smoke.toml`
- Create: `configs/baseline-grid.toml`

**Interfaces:**
- Consumes: original 2D arrays from `load_image`.
- Produces: `BaselineConfig(threshold_method, min_object_size, marker_min_distance, intensity_percentiles=(1.0, 99.8), local_block_size=51, local_offset=0.0)`, `canonical_config_hash(config: BaseModel) -> str`, and `segment_baseline(image: np.ndarray, config: BaselineConfig) -> np.ndarray`.

- [ ] **Step 1: Write failing configuration tests**

  Assert TOML round-trips, canonical hashes independent of key order, rejection of undeclared values, and exact baseline grid values: threshold methods `global_otsu` and `local`, minimum sizes `16, 32, 64`, and marker distances `3, 5, 7`; robust scaling stays fixed at percentiles `(1.0, 99.8)`, and local thresholding stays fixed at block size `51` and offset `0.0`.

- [ ] **Step 2: Write failing baseline tests**

  Test dtype-preserving input immutability, deterministic output, background `0`, consecutive positive labels, empty image behavior, small-object removal, and touching-object separation on synthetic arrays.

- [ ] **Step 3: Run tests and confirm failure**

  Run: `uv run pytest tests/test_config.py tests/test_baseline.py -v`
  Expected: FAIL because configuration and baseline modules do not exist.

- [ ] **Step 4: Implement validated configuration and hashing**

  Use Pydantic models with forbidden unknown fields and SHA-256 over canonical UTF-8 JSON.

- [ ] **Step 5: Implement the baseline adapter**

  Scale a copy from percentiles `(1.0, 99.8)` into `[0,1]`, use `threshold_otsu` or `threshold_local(block_size=51, offset=0.0)`, then apply cleanup/hole filling, Euclidean distance transform, local-maxima markers, and watershed; return a 2D integer label image.

- [ ] **Step 6: Run baseline tests**

  Run: `uv run pytest tests/test_config.py tests/test_baseline.py -v`
  Expected: all tests PASS.

- [ ] **Step 7: Commit**

  ```bash
  git add configs src/microscopy_benchmark/config.py src/microscopy_benchmark/baseline.py tests/test_config.py tests/test_baseline.py
  git commit -m "feat: add classical nuclei segmentation baseline"
  ```

### Task 6: Pretrained StarDist Adapter and GPU Proof

**Files:**
- Create: `src/microscopy_benchmark/pretrained.py`
- Create: `tests/test_pretrained.py`
- Create: `configs/stardist-grid.toml`
- Modify: `src/microscopy_benchmark/config.py`
- Modify: `src/microscopy_benchmark/provenance.py`
- Modify: `src/microscopy_benchmark/cli.py`

**Interfaces:**
- Consumes: original 2D arrays and environment capture from Task 1.
- Produces: `StarDistConfig(percentile_low, percentile_high, probability_threshold, nms_threshold)`, `verify_tensorflow_device(requested_mode: Literal["cpu", "gpu"]) -> dict[str, object]`, `load_stardist_model() -> StarDist2D`, `segment_stardist(image: np.ndarray, config: StarDistConfig, model: StarDist2D) -> np.ndarray`, and CLI command `verify-environment`.

- [ ] **Step 1: Write failing adapter tests with a fake model**

  Assert input immutability, explicit percentile normalization, explicit probability/NMS arguments, 2D integer output, model-call error context, CPU-mode provenance, GPU-mode rejection when TensorFlow returns `[]`, and GPU-mode acceptance only for a nonempty device list.

- [ ] **Step 2: Write failing grid tests**

  Assert percentile pairs `(1, 99.8)`, `(0.5, 99.5)`, `(2, 99.8)` and probability values equal to pretrained default and default ± `0.10` clipped to `[0,1]`; NMS remains at pretrained default.

- [ ] **Step 3: Run tests and confirm failure**

  Run: `uv run pytest tests/test_pretrained.py tests/test_config.py -v`
  Expected: FAIL because the adapter is missing.

- [ ] **Step 4: Implement device verification and model provenance**

  Record TensorFlow/StarDist versions, physical devices, model identifier, model archive URL and registered SHA-256, execution mode, and the exact verification command/output.

- [ ] **Step 5: Implement StarDist loading and segmentation**

  Load only `StarDist2D.from_pretrained("2D_versatile_fluo")`, normalize a copy with `csbdeep.utils.normalize`, pass all thresholds explicitly, and relabel output consecutively without changing instance topology.

- [ ] **Step 6: Run mocked adapter tests**

  Run: `uv run pytest tests/test_pretrained.py -v`
  Expected: all tests PASS without downloading model weights.

- [ ] **Step 7: Verify the actual locked GPU environment**

  Run: `uv run python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`
  Expected for GPU mode: a nonempty list containing one TensorFlow GPU device. If empty, record the failure and switch the planned benchmark mode explicitly to CPU; do not claim GPU acceleration.

- [ ] **Step 8: Commit**

  ```bash
  git add configs/stardist-grid.toml src/microscopy_benchmark/config.py src/microscopy_benchmark/pretrained.py src/microscopy_benchmark/provenance.py src/microscopy_benchmark/cli.py tests/test_pretrained.py
  git commit -m "feat: add pretrained StarDist adapter and device proof"
  ```

### Task 7: BBBC038 Training-Overlap Audit

**Files:**
- Create: `src/microscopy_benchmark/overlap.py`
- Create: `tests/test_overlap.py`
- Modify: `configs/data_sources.toml`
- Modify: `src/microscopy_benchmark/cli.py`
- Modify: `docs/data-provenance.md`

**Interfaces:**
- Consumes: canonical BBBC039 manifest and secure download/extraction primitives.
- Produces: `audit_overlap(bbbc039_manifest: Path, bbbc038_root: Path, output: Path) -> Path`, per-image methods `exact_file_sha256`, `decoded_array_sha256`, and `normalized_similarity_candidate`, plus CLI command `audit-overlap`.

- [ ] **Step 1: Write failing overlap tests**

  Test byte-identical matches, losslessly re-encoded decoded-array matches, intensity-scaled candidate flags, shape mismatch rejection, deterministic ordering, evidence fields for every match, the exact similarity thresholds, and prohibition on converting similarity alone into a confirmed match.

- [ ] **Step 2: Run overlap tests and confirm failure**

  Run: `uv run pytest tests/test_overlap.py -v`
  Expected: FAIL because overlap auditing is missing.

- [ ] **Step 3: Register the authoritative audit source**

  Add only `https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip`, its BBBC038 source page, retrieval metadata, and accepted checksum workflow.

- [ ] **Step 4: Implement exact and decoded-array matching**

  Hash source files and dtype/shape-tagged decoded pixel bytes; record method, BBBC038 image ID, both hashes, and confirmation status.

- [ ] **Step 5: Implement normalized-similarity candidate generation**

  Compare only equal-shape images after independent percentile `(1.0, 99.0)` scaling to `[0,1]`; flag `candidate_unverified` only when Pearson correlation is at least `0.999` and structural similarity with `data_range=1.0` is at least `0.99`. Save both scores and never promote similarity alone to a confirmed match.

- [ ] **Step 6: Build the inclusion manifest**

  Mark official-test images with confirmed BBBC038 matches as excluded from the primary non-overlap cohort while retaining complete-test and overlap-subset membership.

- [ ] **Step 7: Run overlap tests**

  Run: `uv run pytest tests/test_overlap.py -v`
  Expected: all tests PASS.

- [ ] **Step 8: Commit**

  ```bash
  git add configs/data_sources.toml docs/data-provenance.md src/microscopy_benchmark/overlap.py src/microscopy_benchmark/cli.py tests/test_overlap.py
  git commit -m "feat: add BBBC038 overlap audit"
  ```

### Task 8: Validation Search, Selection, and Frozen-Test Gate

**Files:**
- Create: `src/microscopy_benchmark/analysis.py`
- Create: `tests/test_selection.py`
- Create: `configs/benchmark-search.toml`
- Modify: `src/microscopy_benchmark/cli.py`

**Interfaces:**
- Consumes: both segmentation adapters, `evaluate_image`, canonical manifests, and configuration hashes.
- Produces: `run_validation_search(...) -> Path`, `select_configuration(results: pd.DataFrame) -> dict[str, object]`, `freeze_configuration(selected: Mapping[str, object], destination: Path) -> Path`, and CLI commands `smoke`, `search-validation`, and `freeze-config`.

- [ ] **Step 1: Write failing selection tests**

  Assert selection by validation macro F1 at IoU `0.50`, deterministic count-MAE tie-break, stable final tie-break by canonical configuration hash, preservation of every candidate score, and rejection of test-split rows during search.

- [ ] **Step 2: Write failing freeze tests**

  Assert immutable frozen TOML, embedded configuration/input-manifest hashes, explicit execution mode, refusal to overwrite, and rejection when current manifest or environment mode differs.

- [ ] **Step 3: Run selection tests and confirm failure**

  Run: `uv run pytest tests/test_selection.py -v`
  Expected: FAIL because selection and freezing are missing.

- [ ] **Step 4: Implement training smoke and validation search**

  Permit smoke images only from the training split; permit parameter selection only on validation; write predictions and measurements to exploratory run directories that cannot share a path with frozen results.

- [ ] **Step 5: Implement deterministic selection and freezing**

  Save selected configuration, all candidates, selection rule, tie-break evidence, package/environment provenance, and hashes before any test-label access.

- [ ] **Step 6: Run selection tests**

  Run: `uv run pytest tests/test_selection.py -v`
  Expected: all tests PASS.

- [ ] **Step 7: Commit**

  ```bash
  git add configs/benchmark-search.toml src/microscopy_benchmark/analysis.py src/microscopy_benchmark/cli.py tests/test_selection.py
  git commit -m "feat: add validation selection and frozen configuration gate"
  ```

### Task 9: Frozen Batch Evaluation, Confidence Intervals, and Exports

**Files:**
- Create: `tests/test_analysis.py`
- Modify: `src/microscopy_benchmark/analysis.py`
- Modify: `src/microscopy_benchmark/provenance.py`
- Modify: `src/microscopy_benchmark/cli.py`

**Interfaces:**
- Consumes: frozen configuration, inclusion manifest, adapters, metrics, and environment provenance.
- Produces: `run_frozen_evaluation(...) -> Path`, `bootstrap_macro_ci(rows, metric: str, *, resamples: int = 2000, seed: int = 39) -> dict[str, float]`, and CLI command `evaluate-frozen-test`.

- [ ] **Step 1: Write failing batch-export tests**

  Assert per-image CSV values equal direct calculations, exported integer masks reload unchanged, aggregate JSON contains definitions/denominators, result paths are immutable, commands and hashes are recorded, and CPU/GPU or cross-machine rows cannot enter one aggregate.

- [ ] **Step 2: Write failing bootstrap and cohort tests**

  Assert deterministic percentile-bootstrap intervals with `2000` image-level resamples and seed `39`; separately report non-overlap official test, complete official test, and confirmed-overlap subset; label a non-overlap cohort under 10 images as small-cohort descriptive.

- [ ] **Step 3: Run analysis tests and confirm failure**

  Run: `uv run pytest tests/test_analysis.py -v`
  Expected: FAIL because frozen evaluation is incomplete.

- [ ] **Step 4: Implement immutable batch execution and exports**

  Use a run ID derived from frozen config, manifest, and environment hashes; export per-image measurements, aggregate macro/micro summaries, prediction masks, provenance, and the exact command without overwriting an existing run.

- [ ] **Step 5: Implement deterministic confidence intervals and cohort summaries**

  Resample images rather than objects and include the number of images, total reference/predicted objects, and contributing-image counts for metrics with missing values.

- [ ] **Step 6: Run analysis tests**

  Run: `uv run pytest tests/test_analysis.py -v`
  Expected: all tests PASS.

- [ ] **Step 7: Commit**

  ```bash
  git add src/microscopy_benchmark/analysis.py src/microscopy_benchmark/provenance.py src/microscopy_benchmark/cli.py tests/test_analysis.py
  git commit -m "feat: add frozen batch evaluation and exports"
  ```

### Task 10: Condition Analysis, Failure Flags, and Review Packet

**Files:**
- Create: `src/microscopy_benchmark/visualization.py`
- Create: `tests/test_visualization.py`
- Modify: `src/microscopy_benchmark/analysis.py`
- Modify: `src/microscopy_benchmark/cli.py`

**Interfaces:**
- Consumes: images, label masks, match results, and per-image metric rows.
- Produces: `compute_condition_descriptors(image, reference) -> dict[str, float]`, `classify_failure_candidates(match_result, reference, prediction) -> list[dict[str, object]]`, `render_overlay(...) -> matplotlib.figure.Figure`, and CLI command `build-review-packet`.

- [ ] **Step 1: Write failing descriptor and flag tests**

  Assert robust contrast, high-percentile intensity, background estimate, density, median reference area, and centroid-crowding proxy; test merge, split, miss, and false-positive/debris candidate graph rules and the `unverified` label.

- [ ] **Step 2: Write failing deterministic-figure tests**

  Assert representative ranks are stable, exactly 10 unique review overlays are selected when enough images exist, display scaling does not alter source arrays, and overlay legends distinguish reference and predictions.

- [ ] **Step 3: Run visualization tests and confirm failure**

  Run: `uv run pytest tests/test_visualization.py -v`
  Expected: FAIL because visualization is missing.

- [ ] **Step 4: Implement descriptors and exploratory summaries**

  Produce descriptor quartiles and Spearman associations labeled exploratory, including group sizes and multiple-comparison limitations.

- [ ] **Step 5: Implement candidate flags and review packet**

  Select 2 highest-F1 successes, 2 lowest-F1 failures, 2 lowest-contrast remaining images, 2 highest-crowding remaining images, 1 remaining image with the highest unmatched-prediction rate, and 1 remaining image with the strongest merge/split candidate count. Break ties by image ID and backfill missing categories from ascending F1 while preserving uniqueness. Save machine-readable selections, PNG overlays, and a human-review CSV; keep qualitative status incomplete until reviewed.

- [ ] **Step 6: Run visualization tests**

  Run: `uv run pytest tests/test_visualization.py -v`
  Expected: all tests PASS.

- [ ] **Step 7: Commit**

  ```bash
  git add src/microscopy_benchmark/visualization.py src/microscopy_benchmark/analysis.py src/microscopy_benchmark/cli.py tests/test_visualization.py
  git commit -m "feat: add failure analysis and review figures"
  ```

### Task 11: Local Streamlit Inspector

**Files:**
- Create: `app.py`
- Create: `tests/test_app_logic.py`
- Create: `src/microscopy_benchmark/app_logic.py`

**Interfaces:**
- Consumes: loaders, adapters, metrics, overlays, dataset manifests, and frozen run exports.
- Produces: `analyze_upload(...) -> dict[str, object]`, `export_label_mask(labels: np.ndarray) -> bytes`, and a local Streamlit app launched by `microscopy-benchmark app`.

- [ ] **Step 1: Write failing app-logic tests**

  Test dataset and upload modes, required channel selection, unsupported dimensions, JPEG warning/benchmark exclusion, reference-optional behavior, displayed/exported count equality, integer-mask round-trip, exploratory namespace isolation, and frozen-output read-only enforcement.

- [ ] **Step 2: Run app tests and confirm failure**

  Run: `uv run pytest tests/test_app_logic.py -v`
  Expected: FAIL because app logic does not exist.

- [ ] **Step 3: Implement framework-independent app logic**

  Keep all scientific calculations in package functions and return render-ready values, active configuration, provenance status, and downloadable bytes.

- [ ] **Step 4: Build the Streamlit interface**

  Show original image, available reference, both prediction overlays, counts, image metrics, active exploratory/frozen status, downloads, validation errors, and “Research use only; not for clinical diagnosis.”

- [ ] **Step 5: Add and verify the app CLI launcher**

  Run: `uv run microscopy-benchmark app --help`
  Expected: command is discoverable and documents local-only launch behavior.

- [ ] **Step 6: Run app tests**

  Run: `uv run pytest tests/test_app_logic.py -v`
  Expected: all tests PASS.

- [ ] **Step 7: Commit**

  ```bash
  git add app.py src/microscopy_benchmark/app_logic.py src/microscopy_benchmark/cli.py tests/test_app_logic.py
  git commit -m "feat: add local Streamlit nuclei inspector"
  ```

### Task 12: Real-Data Vertical Slice and Held-Out Execution Gate

**Files:**
- Create: `tests/test_real_data_integration.py`
- Create: `docs/benchmark-runbook.md`
- Modify: `configs/smoke.toml`
- Modify: `README.md`

**Interfaces:**
- Consumes: all preparation, segmentation, evaluation, export, and visualization APIs.
- Produces: one reproducible training-image vertical slice and a documented, separately authorized path to validation selection and frozen test execution.

- [ ] **Step 1: Write the real-data integration test**

  Mark it `real_data`; on one training image, run both methods, reload masks/tables, assert exported counts and metrics equal direct calculations, and confirm one overlay exists. Skip with an actionable message when data/model assets are absent.

- [ ] **Step 2: Run the isolated integration test before assets exist**

  Run: `uv run pytest tests/test_real_data_integration.py -m real_data -v`
  Expected: SKIP with exact preparation commands, not PASS.

- [ ] **Step 3: Execute only the approved preparation and training-image smoke workflow**

  Run `prepare-bbbc039`, `audit-overlap`, `verify-environment`, and `smoke` in that order; accept authoritative hashes only after reviewing recorded URL, size, HTTP metadata, and SHA-256 evidence.

- [ ] **Step 4: Verify the vertical slice**

  Run: `uv run pytest tests/test_real_data_integration.py -m real_data -v`
  Expected: PASS with one real BBBC039 training image, both predictions, reloadable masks/table, and overlay.

- [ ] **Step 5: Document the frozen-test gate**

  Require validation search completion, selected-configuration review, frozen hashes, clean environment proof, and explicit user authorization immediately before `evaluate-frozen-test`; do not inspect held-out outputs earlier.

- [ ] **Step 6: Commit**

  ```bash
  git add README.md configs/smoke.toml docs/benchmark-runbook.md tests/test_real_data_integration.py
  git commit -m "test: verify real-data vertical slice"
  ```

### Task 13: Notebook, Research Documentation, and Final Verification

**Files:**
- Create: `notebooks/example_analysis.ipynb`
- Create: `docs/methods.md`
- Create: `docs/limitations.md`
- Create: `docs/contribution-log.md`
- Create: `docs/research-summary.md`
- Create: `docs/licenses-and-citations.md`
- Create: `tests/test_notebook.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: measured exports only; documentation must not contain invented numbers.
- Produces: concise example notebook, one-page measured research summary, complete setup/quickstart/methods/limitations/citations, and final verification report.

- [ ] **Step 1: Write failing documentation-integrity tests**

  Assert the notebook imports package APIs instead of duplicating algorithms, uses no test-label tuning path, README commands exist in Typer help, generated result references resolve, and the research summary refuses to build without measured aggregate files.

- [ ] **Step 2: Run documentation tests and confirm failure**

  Run: `uv run pytest tests/test_notebook.py -v`
  Expected: FAIL because documentation artifacts do not exist.

- [ ] **Step 3: Create the example notebook and documentation**

  Cover environment setup, preparation, training smoke, validation/freeze/test gates, local app launch, provenance, CC0/citations, overlap limitations, manual-reference wording, CPU/GPU separation, and contribution boundaries.

- [ ] **Step 4: Generate the one-page summary only from measured outputs**

  Populate result values programmatically from aggregate exports; otherwise retain an explicit “benchmark not yet run” status rather than placeholders or estimated numbers.

- [ ] **Step 5: Run the complete verification suite**

  Run: `uv run pytest -v && uv run ruff check . && git diff --check`
  Expected: all tests PASS, Ruff clean, and no whitespace errors. Report real-data, model, frozen-test, and human-review checks separately as passed, failed, skipped, or unverified.

- [ ] **Step 6: Perform a clean CLI smoke review**

  Run: `uv run microscopy-benchmark --help`
  Expected: preparation, overlap audit, environment verification, smoke, validation search, freeze, frozen evaluation, review packet, and app commands are all discoverable.

- [ ] **Step 7: Commit**

  ```bash
  git add README.md notebooks docs tests/test_notebook.py
  git commit -m "docs: complete reproducible benchmark documentation"
  ```

### Task 14: Final Scientific Release Gate

**Files:**
- Modify: `docs/research-summary.md`
- Modify: `docs/limitations.md`
- Modify: `docs/contribution-log.md`
- Create: `docs/final-verification.md`

**Interfaces:**
- Consumes: frozen run directory, review packet, human review responses, and complete test evidence.
- Produces: a release decision that distinguishes measured, reviewed, failed, and unverified claims.

- [ ] **Step 1: Verify frozen-run identity**

  Confirm every reported table/figure shares the same environment, execution-mode, frozen-config, input-manifest, and model hashes; fail on any mixed provenance.

- [ ] **Step 2: Record human review status**

  Incorporate responses for the fixed 10 overlays and retain `unverified` labels for unanswered or ambiguous merge/split, dim-nucleus, debris, or crowding judgments.

- [ ] **Step 3: Audit claims against evidence**

  Check that no text claims independent generalization, diagnosis, biological discovery, expert annotations, completed GPU execution, or completed qualitative evaluation without matching evidence.

- [ ] **Step 4: Write the final verification report**

  List exact commands, versions, hashes, cohort sizes, passed/failed/unverified items, and whether the non-overlap cohort is below 10 images.

- [ ] **Step 5: Run final checks**

  Run: `uv run pytest -v && uv run ruff check . && git status --short --branch`
  Expected: tests and lint PASS; only deliberately generated, Git-ignored research outputs remain outside version control.

- [ ] **Step 6: Commit**

  ```bash
  git add docs/research-summary.md docs/limitations.md docs/contribution-log.md docs/final-verification.md
  git commit -m "docs: finalize nuclei benchmark evidence report"
  ```
