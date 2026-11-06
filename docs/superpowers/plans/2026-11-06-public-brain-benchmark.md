# Public brain fluorescence benchmark implementation plan

> Execute natively using superpowers:executing-plans, task by task.

**Goal:** Import existing FNC v2 green labels and compare fixed watershed,
StarDist and Cellpose predictions without requiring user annotations.

**Architecture:** A strict FNC adapter reads official images, binary masks and
per-cell COCO polygons into an auditable manifest. A separate runner evaluates
fixed configurations and exports scores, masks and identical-contrast overlays.
Cellpose runs in a separate pinned environment to preserve the working app.

**Tech stack:** Python 3.11, existing NumPy/scikit-image metrics, StarDist 0.9.2,
Cellpose 4.2.1.1 with PyTorch 2.7.1 / torchvision 0.22.1.

**Spec:** ../../public-data-direction.md; user authorized execution 2026-11-06.

## Global constraints

- No user-drawn labels. Never use assistant masks as references.
- Preserve published trainval/test splits; no tuning using test scores.
- Green collection names do not imply Iba1; record actual stain and modality.
- Public scores do not establish accuracy on lab ND2 images. Pretraining overlap
  remains unverified, so scores are descriptive rather than independent claims.
- Downloaded data, model weights and reports stay outside tracked source files.

## Review focus

- Nonstandard COCO parallel cell lists must not collapse touching cells.
- Missing images, duplicated annotations, unsafe paths and malformed polygons
  must be rejected or explicitly logged, never silently scored.
- Overlapping polygons require explicit reporting and a deterministic convention.
- Binary masks and instance references represent different evaluation targets.
- Each model must receive identical pixels; image identities and hashes persist.

### Task 1: Dataset adapter

**Files:** src/microscopy_benchmark/public_data.py; tests/test_public_data.py;
configs/fnc-green.json.

**Interfaces:** prepare_fnc(root: Path, output: Path) -> dict; load_fnc_sample(row:
dict, root: Path) -> tuple[ndarray, ndarray, ndarray]. Manifest records split,
source-relative paths, hashes, shape, object count and overlap convention.

- [x] Write and run failing fixtures for touching polygons, missing image audit,
  duplicate annotations, unsafe filenames, invalid polygons and shape mismatch.
- [x] Implement strict native-image loading, polygon rasterization and manifest.
- [x] Download green archive, verify SHA256 against the published torch-em loader,
  inspect original metadata, import both splits and document exclusions.
- [x] Run adapter tests; adapter/configuration included in final feature commit.

### Task 2: Model comparison

**Files:** src/microscopy_benchmark/public_benchmark.py;
scripts/cellpose_worker.py; requirements-cellpose.txt;
tests/test_public_benchmark.py; docs/public-brain-benchmark.md.

**Interfaces:** run_public_benchmark(manifest: Path, root: Path, output: Path,
split: str, limit: int, models: tuple[str,...], cellpose_python: Path | None)
-> dict. Reuse evaluate_image and aggregate_metrics. Output per-image CSV,
summary JSON, native/reference/prediction TIFFs and overlays. Worker exchanges
input/output NPY files and records package/model/weight/device identity.

- [x] Write and run failing tests covering sample selection independent of
  reference content, wrong-shaped predictions, changed source hashes, separate
  instance/binary scoring and immutable output directories.
- [x] Implement fixed-seed sample selection, lazy model adapters, worker and
  report artifacts; validate finite 2D inputs and integer nonnegative labels.
- [x] Run adapter/runner tests; install optional Cellpose environment and run
  fixed models on a documented public subset, without parameter search.
- [x] Inspect overlays, run the full suite and Ruff, record results/limitations,
  and commit the completed comparison workflow.

## Execution record

- Existing feature worktree reused; no main branch changes or deployment.
- Native execution was chosen earlier in this conversation; no new approval
  needed for the user's requested download, local environment or benchmark.
