# Batch Analytics

Use **Batch Analytics** in the local app to bring together selected-plane
and batch exports. Enter one run folder per line. Each folder contains
`status.json`, `provenance.json`, and an `image-*` directory per file. For a
downloaded ZIP, extract it locally and enter the extracted folder. The importer
reads exported metadata and CSVs. It uses original image paths as identifiers
and does not open those images.

## Try it with the synthetic CPU demo

Generate the synthetic OME-TIFF and export Z 2 using the
[CPU demo instructions](../README.md#run-the-cpu-demo). The CLI prints the
new run path. The selected-plane UI also displays the folder after export.

From the project root, create a specimen manifest for the synthetic stack:

```bash
uv run --locked --no-dev python - <<'PY'
import hashlib
from pathlib import Path

source = Path("data/demo/synthetic.ome.tif")
with source.open("rb") as image:
    sha = hashlib.file_digest(image, "sha256").hexdigest()
manifest = source.with_name("specimens.csv")
manifest.write_text(
    "source_sha256,specimen_id,animal_id,group,region,staining_batch\n"
    f"{sha},S01,Mouse01,Synthetic control,Hippocampus,B01\n",
    encoding="utf-8",
)
print(manifest.resolve())
PY
```

Enter the run folder and manifest path, then click **Import runs**. Expect
one included export item, one field, one specimen and one animal. The image
table contains two marker rows. For DAPI it reports two labeled nuclei in a
4,096-pixel ROI with 0.5 µm XY spacing. The resulting density is
1,953.125 labeled regions/mm² sampled. For Iba1, one labeled signal region
covers 96 pixels or 24 µm². Both rows are generated from synthetic shapes.

The manifest uses one row per source SHA-256, found in the export's
`image-*/input.json`. Additional source stacks can share a specimen or animal
ID. Each specimen must map to a single animal and group, and each animal must
map to a single experimental group. Region and staining batch are source
annotations and remain separate in summaries. The manifest is optional.
Fields without a matching entry remain available at image and object level
with a QC flag. Supply stable specimen IDs across runs.

## Download schema, version 1

| Download | Row grain and key | Contents |
| --- | --- | --- |
| `batch-images.csv` | One marker per included export item, keyed by `record_id, marker` | Original image-summary columns, acquisition and specimen identities, QC flags, calibrated ROI area, and count density. |
| `batch-objects.csv` | One detected label per export item and marker, keyed by `record_id, marker, label_id` | Original object measurements with the same context and channel. Object centroids are full-plane pixel coordinates. |
| `batch-specimens.csv` | One specimen, region, staining batch, cohort, marker and channel | Unique field and source counts, sampled counts and areas, mean count per field, pooled positive fraction, and pooled count density. Animal and group IDs are retained. |
| `batch-qc.csv` | One import outcome per item or invalid run, including repeated imports | Included, failed, invalid, duplicate and conflict outcomes with source context and reasons where available. |
| `batch-report.json` | One report for the current view | Schema version, selected filters and totals, unfiltered import outcomes by status, run provenance, aggregation rules, and filtered specimen rows. |

`image_id` hashes the exported source checksum and zero-based series,
position, time, and Z indices. It identifies a native acquisition plane
across reruns. `record_id` hashes the local run path and item directory and
identifies the imported file set. Moving a run changes that record ID. Keep
the original exports for audit. `analysis_config_id` hashes the panel,
settings, recorded software versions, execution mode and validation status.
The cohort extends that identity with recorded calibration, image dtype,
significant bits, objective, series/time/Z indices, acquisition channel names,
and marker algorithms.
Unknown XY calibration is isolated per acquisition plane. StarDist items
are isolated per record because current exports lack complete model identity.

The import validates marker assignments, native-plane bounds, ROI size,
object IDs, counts and areas, and physical units against exported metadata.
It lists failed items from partial or failed runs and uses only their completed
items. Identical CSVs for the same field and cohort count once. Conflicting
CSV content for the same key is reported and excluded. Alternate analyses of
the same plane remain in separate cohorts. QC also identifies missing
manifest entries or calibration, unconfirmed mappings, missing or nonfinite
intensity values, empty masks, and recorded saturation. Review flags before
using the data.

## Interpret the measurements

- `roi_area_um2` is ROI pixels multiplied by X and Y spacing. When spacing is
  absent, physical-area and density fields stay blank. `count_density_per_mm2`
  is detected region count divided by sampled ROI area in mm².
- Specimen positive fraction divides total positive pixels by total ROI pixels
  within one compatible cohort and marker. Specimen density divides summed
  detected regions by summed calibrated ROI area. Both are area-weighted
  summaries. Raw intensity columns remain in the image and object downloads.
- Counts and densities describe detected 2D regions in sampled fields. A
  region can include multiple structures. Adjacent or overlapping fields can
  observe the same object, and an animal can contribute several specimens.
  The dashboard reports distinct animal IDs and makes no inferential group
  comparisons. It cannot infer independence or review biological accuracy.
- A compatible export cohort controls what the app can observe. Matching
  metadata cannot establish comparable exposure, staining, tissue sampling,
  pre-processing outside LabLens, or local code revisions missing from older
  export provenance. Only compare intensities under a separately established
  acquisition protocol.

Exports and reports retain local paths and researcher-supplied specimen
metadata. Review those fields before sharing.

Use the [local experiment registry](experiment-registry.md) to persist an
import and revisit its measurements without loading the run folders again.
