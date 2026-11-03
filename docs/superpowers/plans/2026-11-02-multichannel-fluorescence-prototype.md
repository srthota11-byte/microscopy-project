# Multichannel Fluorescence Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a local configurable multichannel research prototype on the three supplied ND2 stacks and documented public examples.

**Architecture:** Add an axis-aware reader and pure panel/measurement modules beside the unchanged benchmark APIs. A sequential workflow exports immutable exploratory runs; a separate Streamlit workflow uses the same functions.

**Tech Stack:** Python 3.11, uv, nd2, tifffile, NumPy, scipy, scikit-image, Pydantic, pandas, matplotlib, Streamlit.

**Spec:** `docs/superpowers/specs/2026-11-02-multichannel-fluorescence-prototype-design.md`

## Global Constraints

- Provisional blue=DAPI, green=Iba1, red=CD68, far red=MC1; mapping confirmation remains separate from validation.
- Every prototype result is `experimental_unvalidated`; no full 3D quantification, atomic tau-fold identification or clinical interpretation.
- Read native planes for quantification; maximum-intensity projections are display-only.
- No original-file mutation, external lab-image upload, image bytes in Git or frozen-result overwrite.
- Unknown calibration remains unknown; physical measurements require measured XY spacing.
- Keep legacy loaders/adapters/benchmark commands usable and run their regression tests.
- Local-only launch, CPU-capable processing, original lab files outside Git; remote deployment deferred.
- Use Windows Git in the existing worktree and WSL Python/uv; do not move the repository.
- Initial public downloads target at most 1 GB combined; license and provenance must be checked.

## Review Focus

- Nonstandard axis layouts and unavailable scenes: Task 1 tests reject implicit selections and unsupported axes.
- Stale UI data after changing file/plane/panel: Task 5 tests compare complete request fingerprints.
- Native intensity versus display normalization: Tasks 2/3 test immutability and nonclipped background subtraction.
- Incomplete exports and partial batch failures: Task 4 tests preserve completed cases and mark incomplete status.
- Unverified marker identity and absent calibration: Tasks 2/4 tests persist provisional state and pixel-only units.

## File structure and interfaces

- `volume_io.py`: `VolumeInfo` dataclass; `inspect_volume(path, *, series=0)` and `read_plane(path, *, channel, z=0, time=0, position=0, series=0)`; `read_projection` for display.
- `panels.py`: Pydantic `Marker`, `PanelConfig`, `AnalysisSettings`; preset loading and request fingerprinting.
- `measurements.py`: `analyze_plane(channels: Mapping[str, ndarray], panel, settings, *, pixel_size_um=None, significant_bits=None, model=None) -> dict`; pure scientific results.
- `multichannel.py`: `run_multichannel(paths, panel, settings, output_root, *, plane_policy="middle", z=0, time=0, position=0, series=0) -> Path`; exports, per-file status, checksums and bundle.
- `multichannel_ui.py`: separate Streamlit workflow importing these package functions.
- `configs/panels/*.json`: provisional lab preset and unassigned illustrative templates.
- `configs/public-examples.json`: source catalog; `docs/multichannel-prototype.md`: use and evidence.

### Task 1: Calibrated ND2 and OME-TIFF reader

**Files:** create `src/microscopy_benchmark/volume_io.py`, `tests/test_volume_io.py`; modify `pyproject.toml`, `uv.lock`.

**Interfaces:** produce `VolumeInfo(path, sizes, dtype, channel_names, pixel_size_um, significant_bits, objective, series)` and reader signatures above. Sizes use canonical `P,T,Z,C,Y,X`; omitted axes are singleton. XY calibration tuple order is `(x,y)`; z step separate metadata field. No whole-stack ND2 array conversion for previews.

- [ ] Write failing tests: fake ND2 exposes Z=46,C=4,Y=X=1024, spacing=.28772249/.5 and proves one read_frame call for a selected plane; out-of-range C/Z/time/P and unsupported axes fail; inspect never reads pixels. Synthetic OME-TIFF TCZYX retains channels/dtype and calibration; missing calibration remains None; grayscale gets singleton axes. Test explicit series and reject ambiguous sample axes.
- [ ] Run `uv run pytest tests/test_volume_io.py -q`; expect missing-module failure.
- [ ] Add locked `nd2` dependency, implement metadata parsing and selected-plane reads. Use ND2 sequence-coordinate lookup, TIFF series axes and page/memmap access as supported; never silently reshape ambiguous axes. Close readers deterministically. Display projection streams Z planes.
- [ ] Run focused tests, Ruff and dependency import; expect green. Read metadata/one plane of all three real ND2 files without exporting images yet.
- [ ] Commit `feat: add calibrated multichannel volume import`.

### Task 2: Panel configuration and display transforms

**Files:** create `panels.py`, `tests/test_panels.py`, `configs/panels/lab-provisional.json`, `configs/panels/tau-template.json`, `configs/panels/glia-template.json`.

**Interfaces:** marker fields `name`, `channel: int|None`, `roles: list[Literal[nuclei,cell_signal,puncta,regional,intensity]]`; panel fields `schema_version=1`, `name`, `mapping_confirmed=False`, `markers`; settings include per-marker threshold method Otsu/manual, native manual threshold, min area, background scalar/ROI, full-frame/rectangular analysis ROI and nucleus config. `display_scale(array, low=1, high=99.8)` produces a new float image. `request_fingerprint(path, selection, panel, settings)` hashes size/mtime and canonical config for UI staleness (exports use actual file hashes).

- [ ] Write tests rejecting duplicate channel/name, unsupported roles/thresholds and invalid ROI coordinates; allow None/unassigned template channels. Changing marker name cannot change roles. Provisional lab mapping 0/1/2/3 and all templates remain unvalidated. Fingerprints change with file/axis/settings changes; display transforms preserve native arrays.
- [ ] Run `uv run pytest tests/test_panels.py -q`; expect missing-module failure.
- [ ] Implement validated frozen configuration, JSON load/save, role assignments and display-only scaling. Lab roles: DAPI nuclei, Iba1 cell_signal, CD68 puncta, MC1 regional; all permit intensity summaries.
- [ ] Run focused tests and Ruff; expect green.
- [ ] Commit `feat: add configurable fluorescence panels`.

### Task 3: Generic exploratory measurements

**Files:** create `measurements.py`, `tests/test_measurements.py`.

**Interfaces:** consume mappings of marker names to native selected planes and Task 2 configs. Return masks, per-object records, image summaries, spatial associations, QC and explicit experimental status. Optional model only used for explicitly selected StarDist nuclei mode.

- [ ] Write hand-checkable tests: raw mean/sum, scalar/median-background ROI subtraction without clipping; calibrated area versus pixel area; ROI boundaries; nuclei reuse watershed; cell_signal/puncta connected regions with connectivity=1 and min area=16 defaults; regional positive fraction and empty denominator conventions (None when no compartment/objects). Test punctum centroid inclusion, intersection/compartment area and intersection/target area separately. Test significant-bit saturation and absent-bit-depth unknown; object border flags; labels and input immutability.
- [ ] Run `uv run pytest tests/test_measurements.py -q`; expect missing-module failure.
- [ ] Implement `analyze_plane`; thresholds operate on native intensities using Otsu or explicit native manual value. Restrict masks and denominators to ROI; preserve full frame coordinates. Cell-signal regions do not become named individual microglia. Label with int32 consecutive IDs; units recorded; no object training or biological classification.
- [ ] Run tests and Ruff; expect green.
- [ ] Commit `feat: add multichannel exploratory measurements`.

### Task 4: Immutable exploratory batch runs and CLI

**Files:** create `multichannel.py`, `tests/test_multichannel.py`; modify `cli.py`.

**Interfaces:** consume Tasks 1-3; produce `run_multichannel` and `bundle_run(run_path)->bytes`; CLI `inspect-volume` and `analyze-multichannel` with local paths, panel/settings files, output root and explicit selections.

- [ ] Write tests using small synthetic OME-TIFF: correct selected native plane, middle resolves per file, actual SHA256, provisional mapping state, label round trip and CSV counts/intensity equal direct calculations. Missing/invalid channel fails only that batch item. Reject frozen outputs, unsafe IDs and source/output collisions; fresh directory on each run; bundle excludes originals. Export metadata, command, environment versions, settings/selection, masks, object/image/association tables, QC figures with calibration, per-item errors and final status.
- [ ] Run `uv run pytest tests/test_multichannel.py -q`; expect missing-module failure.
- [ ] Implement sequential `run_multichannel`, optional StarDist explicit download path, background settings, immutable output and robust partial batch disposition. Preserve source paths only in local results. Write status before work and finalize as complete/partial/failed. Fingerprint actual source before/after export or reject changed source.
- [ ] Run focused tests, full regression suite and Ruff; expect green. Verify both CLI help commands.
- [ ] Commit `feat: export multichannel exploratory batch runs`.

### Task 5: Multichannel inspector workflow

**Files:** create `multichannel_ui.py`, `tests/test_multichannel_ui.py`; modify `app.py`.

**Interfaces:** consume the reader/config/measurements/export APIs; keep legacy modes. Store request fingerprint and derived results in session state, hide stale downloads on mismatch.

- [ ] Write AppTest/helper tests for local file open, channel mapping, Z selection, provisional status, ROI/settings changes marking results stale, contrast-only changes retaining analysis, result tables and bundle downloads, invalid-file errors, no automatic model download and legacy mode discoverability.
- [ ] Run `uv run pytest tests/test_multichannel_ui.py -q`; expect missing-module failure.
- [ ] Implement UI: source metadata, local path/multifile list, scene/time/Z controls, individual/merged previews and display-only projection, editable preset load/save, role threshold/background controls, analysis and background rectangles, explicit Analyze/Export actions, overlays and tables. Use lazy reads and bounded caching; keep expensive analysis behind buttons. Optional pretrained download occurs only on explicit user action.
- [ ] Run tests and Ruff; launch localhost app and conduct a browser smoke review if available. Record tested interactions and any unverified visual checks.
- [ ] Commit `feat: add multichannel fluorescence inspector`.

### Task 6: Public examples and local real-data verification

**Files:** create `configs/public-examples.json`, `scripts/verify_multichannel.py`, `tests/test_multichannel_real_data.py`; update provenance docs.

**Interfaces:** catalog candidates retain exact source/license/asset verification states; verification uses CLI/package APIs, never duplicates algorithms. Lab paths supplied by CLI/env rather than hard-coded in tests.

- [ ] Add opt-in real-data tests: actionable skip without assets, metadata and plane reads for supplied files, one provisional panel/export equality check, real public image import when available. Register pytest marker.
- [ ] Run before configured assets; expect explicit skip, never a false pass.
- [ ] Inspect official candidate repositories/archive APIs for licensed raw images. Download bounded subset <=1GB combined using safe streaming/checksums/extraction; document inaccessible candidates and annotation provenance. Demonstrate at least one external image import or record blocked/unverified with exact reason. No external upload.
- [ ] Run local verification on three lab files, one full-panel native plane end-to-end, reload masks/tables and compare values; save runtime/memory observations and source hashes outside Git. No biological validation claims. Run opt-in tests against actual assets; report pass/skip/failure individually.
- [ ] Commit `test: verify multichannel lab and public examples`.

### Task 7: Documentation and final review

**Files:** create `docs/multichannel-prototype.md`; modify README, licensing/provenance docs as present.

**Interfaces:** publish exact commands, presets, limitations and measured evidence without estimated results; no network deployment.

- [ ] Document approved scope, setup/launch/local paths, axis semantics, marker confirmation versus algorithm validity, 2D versus projection, measurement definitions/units, output structure, batch errors and public-data licenses/citations. Explain original benchmark remaining work.
- [ ] Run `uv run pytest -q`, `uv run ruff check .`, Windows `git diff --check`, new CLI help and opt-in real-data checks separately; report current outcomes.
- [ ] Commit `docs: document multichannel research prototype`.
- [ ] Dispatch fresh whole-branch review with spec/plan/ledger, address important findings with regression tests, and leave a clean worktree. Do not merge or publish without a separate instruction.
