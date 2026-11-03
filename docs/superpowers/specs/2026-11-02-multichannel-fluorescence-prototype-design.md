# Multichannel fluorescence research prototype

## Intent and decisions

Build a configurable local research application for multichannel confocal mouse
brain imaging in a tau/Alzheimer's laboratory. The user chose a **broad prototype**
over completing one validated staining assay first. Breadth means reusable
measurement types and editable marker panels, not a model that recognizes every
antibody or a claim that every measurement is biologically validated.

User decisions: use existing tools/models where useful; start with the supplied
ND2 images; provisionally map blue=DAPI, green=Iba1, red=CD68, far red=MC1 pending
mentor confirmation; defer 4-HNE-specific analysis; use public examples to expand
coverage. Remote analysis on the user's PC is a future delivery direction, not a
network deployment authorized by this design.

Builder proposals: retain Python 3.11, uv, the current package and Streamlit;
implement CPU-capable classical baselines first; use nd2 and tifffile readers;
make quantitative analysis explicitly 2D in this release while supporting browsing
3D stacks. These choices are reviewable defaults, not user-supplied requirements.

## Existing state and paths

The implementation worktree is
`C:\Users\srtho\Documents\Microscopy Project\.worktrees\nuclei-benchmark`
(branch `feat/nuclei-benchmark`). The chat workspace
`C:\Users\srtho\Downloads\Microscopy Analysis` currently holds the lab data,
not the Git repository. Do not move or duplicate the repository silently.

Existing package provides strict 2D loading, classical watershed and pretrained
StarDist adapters, metrics, frozen benchmark exports and a local inspector.
Keep those interfaces and the original BBBC039 experiment usable. The new
prototype is an exploratory workflow, separate from frozen benchmark results.
The prior benchmark plan is incomplete; this design changes immediate priority
and does not mark its remaining real-data and release tasks complete.

Local inputs, outside Git:

| File under `Downloads\Microscopy Analysis\Microscopy Data` | Z planes | Shape per channel |
| --- | ---: | --- |
| 746_Iba1_Cd68_Mc1_DG-1.nd2 | 46 | 1024 x 1024 |
| 755_Iba1_Cd68_Mc1_DG_1.nd2 | 53 | 1024 x 1024 |
| 756_Iba1_Cd68_Mc1_DG_2.nd2 | 62 | 1024 x 1024 |

All contain four channels, uint16 storage with metadata indicating 12 significant
bits, XY spacing approximately 0.28772249 micrometers and Z spacing 0.5
micrometers, and a 40x oil objective. Metadata and one middle frame per file have
been read successfully; full-volume integrity and analysis remain unverified.
Recorded channel names are Blue, Green, Red and Far Red, not antibody identities.

## Approaches considered

1. Lab-first: validate one fixed DAPI/Iba1/CD68/MC1 workflow before adding panels.
   Easier to establish scientific validity, narrower demonstrations. Not selected.
2. Broad prototype: configurable channels and generic analysis roles with panel
   presets, per-panel validation status and curated examples. Selected by user.
   Costs more configuration and carries explicitly experimental measurements.
3. Universal automatic marker interpretation/training from scratch is outside
   scope: filenames, colors and pretrained segmentation cannot establish antibody
   identity or biological interpretation.

## First-release scope

### Import and calibrated viewing

- Read ND2 metadata and frames lazily without loading entire stacks for preview.
  Add metadata-driven OME-TIFF import; retain existing grayscale/RGB behavior.
- Represent axes explicitly. Select scene/series, time, Z and channel when
  present; reject ambiguous axes instead of guessing. Non-spatial selections
  must be fixed before analysis. Support single images as singleton Z stacks.
- Display source dtype, stored/significant bit depth when available, channel
  names, dimensions, objective and physical spacing. Unknown calibration stays
  unknown and measurements use pixels, not invented micrometers.
- Provide individual-channel and merged previews, a Z slider, and optional
  maximum-intensity projection **for display only**. Quantification uses the
  selected native plane; projection-derived cell counts or intracellular claims
  are not part of this release.
- Contrast controls affect display copies only. Preserve original intensities,
  originals on disk and channel ordering.
- Local-path opening handles the supplied large files without a browser upload.
  Keep local-path access local-only; future remote access requires an access
  design. Never upload lab data externally or add image bytes to Git.

### Marker panels and analysis roles

A versioned panel configuration maps source channel indices to user-entered
marker names, roles and confirmation status. Require unique channel mappings for
the initial schema; allow multiple roles to reference the same mapped marker.
Unassigned channels remain viewable. Roles: nuclei, cell-associated signal,
puncta, regional marker signal, and generic intensity. Role and marker are
separate: changing a marker name does not silently change its algorithm.

Ship a provisional DAPI/Iba1/CD68/MC1 preset. Export its unconfirmed status until
the user explicitly records mentor confirmation. No automatic identity inference
from appearance, filename or color. Additional panels may be created and saved
without code changes. Include illustrative tau/neuronal/glial panel templates
with unassigned channels and no assertion of validation. 4-HNE remains a future
named preset; generic intensity analysis does not require that preset.

### Generic 2D exploratory measurements

- Nuclei: reuse classical watershed; expose pretrained StarDist as optional with
  explicit model download action and provenance. Do not apply a nuclei model to
  entire branched microglia by default.
- Cell-associated signal: thresholded foreground masks and connected regions,
  labeled signal regions rather than individual microglia unless independently
  validated. Record connectivity, threshold and size cleanup settings.
- Puncta: threshold and connected-component baseline with minimum area, reporting
  count, centroid, area and mean/integrated source intensity. Touching puncta may
  merge and unresolved puncta are not claimed as resolved biological objects.
- Regional signal: positive area/fraction plus source-intensity summaries within
  a full-frame or rectangular ROI. Pixel counts and calibrated areas are both
  retained when XY calibration is known.
- Cross-channel measurements: punctum centroid inclusion and mask-overlap
  fractions in a selected compartment; compartment intensity for other channels.
  Call these spatial associations in a selected plane, not proof of uptake,
  phagocytosis, molecular interaction or 3D colocalization.
- Background: configurable per-channel scalar, default zero, optionally estimated
  from an explicit rectangular background ROI. Retain raw and corrected mean and
  integrated intensities; correction is subtraction without clipping. Record
  ROI coordinates and estimator. Reject an empty/out-of-bounds ROI.
- Use native values for intensity measurements. Segmentation may normalize a
  copy; export that transform and threshold units separately. Do not compare
  intensity numerically between acquisition/staining batches without a separately
  justified normalization method.
- Basic QC: report selected-plane min/max, saturation fraction only when the
  recorded bit range is available, empty masks and border-touching objects.
  Distinguish missing metadata from a passed QC check.

Default thresholds/settings are prototype starting points, adjustable per role,
saved with every run. Every result remains `experimental_unvalidated` until a
separate annotated-image validation establishes a scoped claim. Channel mapping
confirmation is distinct from algorithm validation.

### Application, batch and exports

Extend the Streamlit inspector with a separate multichannel workflow, keeping
legacy benchmark and frozen-results modes. Sequence: local file -> metadata ->
axis/channel/panel selection -> plane/ROI/settings -> preview -> analyze -> review
overlay/tables -> export. Explicit buttons trigger expensive work; changing
display contrast must not rerun segmentation. Persist results in session state
with an input/settings fingerprint and mark stale results when inputs change.

Support sequential local batch execution over selected files with one recorded
plane policy (explicit index, or middle plane). Record the resolved Z index and
position per file; never silently project stacks. Validate channel compatibility
per file; record failures independently and preserve completed outputs. Do not
pool all files as independent mice or automatically calculate treatment p-values.

Each new exploratory run gets a fresh directory and exports:

- input inventory, file checksum and metadata; scene/time/Z/ROI selection;
- panel and configuration JSON with mapping/validation states and software versions;
- integer label TIFFs, binary masks, object CSVs and image-summary CSV;
- per-channel/merged QC PNGs with scale information when calibrated;
- run status and errors, method descriptions and limitations;
- downloadable bundle containing derived results, not the original ND2 by default.

Use safe generated filenames, exclusive run directories and source checksums.
No overwrite of originals or frozen results. A failed run is clearly incomplete.
Checksums may be cached against size and modification time for previews, but
compute/verify the actual checksum at export. Explicitly report CPU/GPU mode;
current TensorFlow discovery returned no GPU. This release may run fully on CPU.

## Public-data examples

Maintain a small catalog with source URL/DOI, license, download URL when verified,
size/checksum, channels, dimensionality, sample context, annotation availability
and what each sample tests. Distinguish `candidate`, `download_verified`,
`import_verified` and `analysis_reviewed`. A publication figure is not raw
quantitative input. Predicted masks are not expert ground truth.

Initial candidates:

- MicrogliaMorphology study materials: https://osf.io/8t5c2/
  Associated publication https://pmc.ncbi.nlm.nih.gov/articles/PMC11289588/
  Advertises input images/data/code; verify files, modality and license before downloading.
- EMBL microglia-morphometry example intensity images and segmentation outputs:
  https://github.com/embl-cba/microglia-morphometry
  Verify target download, license and annotation origin.
- BioImage Archive discovery: https://www.ebi.ac.uk/bioimage-archive/
  Select one additional raw multichannel tissue example after inspecting the
  actual archive entry. Do not treat an archive homepage as a dataset.

Builder may choose bounded representative subsets (target at most 1 GB initial
public downloads combined), document accepted licenses/checksums, and skip an
unavailable candidate with a precise reason. Fetch with timeouts, partial-file
handling and safe archive extraction. Public verification must include at least
one actual external image import, or delivery explicitly reports that check as
blocked/unverified. Public examples test technical coverage, not generalization
to the lab's antibodies. Local lab images remain private and never enter examples
distributed with the project.

## Acceptance and delivery

1. Tests exercise ND2/OME-TIFF axis selection, calibration, source immutability,
   no accidental full-stack preview reads and handling of unknown channel identity.
2. Synthetic hand-checkable masks validate counts, areas, raw/corrected intensity,
   ROI handling, punctum assignment and overlap denominators, including empty cases.
3. All three local ND2 files import and selected planes can be previewed. One
   file runs the provisional panel end to end; masks reload unchanged and exported
   metrics equal direct package calculations. Record performance/memory observations.
4. Public catalog entries distinguish verified assets from candidates; demonstrate
   at least one external raw image import if a suitable licensed asset is accessible.
5. App tests verify axis/panel edits, stale-result behavior, downloads and errors;
   a browser smoke review verifies actual local interaction. Report any missing
   browser or mentor review explicitly.
6. Existing benchmark tests stay green. Outputs remain exploratory and no original
   held-out benchmark test evaluation is triggered by this prototype.
7. Document launch commands, panel configuration, limitations and measured checks.
   Deliver a working local prototype before undertaking remote job infrastructure.

## Deferred and builder discretion

Deferred: remote authentication/uploads/queues, universal marker recognition,
full 3D cell/punctum segmentation and volumetric inference, detailed microglial
skeleton morphology, biological activation classification, atomic tau-fold
classification, model training, clinical use and 4-HNE-specific validation.

Builder owns module boundaries, validated configuration classes, caching strategy,
test fixtures, plotting layout and exact classical defaults. Prefer small adapters
and pure scientific functions reusable outside Streamlit. Keep model licenses and
code citations separate from public-image licenses. Any further dependency must
resolve in the locked Python 3.11 environment; report conflicts before replacing
the benchmark environment.
