# Local experiment registry

In **Batch Analytics**, open **Experiment registry** and choose
**Create or open database**. The default location is
`data/registry/experiments.sqlite3` under the directory where you launched
LabLens. It is covered by the repository's `data/` ignore rule. To use a
different experiment database, enter its local path and open it explicitly.

Load the original run folders and optional specimen manifest through
Batch Analytics. Click **Save current import to registry** to persist the
validated result. The existing file-based view and its downloads remain
available. You can open a registry and browse saved measurements without
loading the original exports. Use a separate database for experiments
whose specimen or animal IDs refer to different entities.

Try the [synthetic CPU workflow](../README.md#run-the-cpu-demo) and its
[synthetic specimen manifest](batch-analytics.md#try-it-with-the-synthetic-cpu-demo).
Saving that import creates one acquisition, one plane, one analysis, and
two image–marker rows. Specimen `S01` links to animal `Mouse01`. The DAPI row
contains two detected regions and the Iba1 row contains one. Importing the
same folder again logs a duplicate and leaves the measurement counts intact.

## Schema and versioning

| Tables | Identity and relationships |
| --- | --- |
| `experimental_groups`, `animals`, `specimens`, `brain_regions` | Stable names or manifest IDs. Each specimen belongs to one animal and each animal to one group. |
| `acquisitions` | Source SHA-256 identifies acquired file bytes. Specimen, brain region, and staining batch are optional. |
| `image_planes`, `acquisition_channels` | Planes have unique source/series/position/time/Z coordinates. Channels are unique by source and zero-based index. |
| `analysis_configurations`, `analysis_runs` | Configuration ID identifies the validated panel, settings, and recorded software state. Runs preserve exporter provenance and the recorded analysis date, when supplied. |
| `analysis_items` | One stored measurement set per acquisition plane and compatibility cohort. It keeps the effective ROI, native dimensions, calibration and source path for that item. |
| `image_measurements`, `object_measurements` | Image–marker rows and per-label object rows. Composite foreign keys link channels and object labels to the parent analysis item. Measurement units follow Batch Analytics. |
| `import_history`, `import_outcomes` | Import timestamps and item outcomes with duplicate, conflict, validation, or export failure details. |

The application identifies its schema with SQLite's `application_id` and
`user_version`. Opening an empty SQLite file migrates it atomically from
version 0 to 1. Existing version 1 files reopen in place. Unrelated
databases and unsupported versions are rejected. The app enables foreign
keys on each connection. When using a separate SQL client to write data,
enable them on that connection too.

## Import rules

- The registry consumes a validated Batch Analytics result. File uploads of
  standalone combined CSVs are outside version 1 because those CSVs alone
  lack the run provenance and validation context.
- Identical measurements for the same field and cohort are stored once,
  even when the export folder is copied or renamed. Different measurement
  values for that key produce a conflict and preserve the stored record.
  Distinct configurations, recorded calibrations, or planes keep their
  own records. StarDist exports with incomplete model identity stay
  isolated by export identity and plane.
- A later identical import may fill a missing specimen association.
  Conflicting nonempty specimen, animal, region, batch, or group
  assignments are logged. Updating an association through the app is
  outside version 1.
- Validation failures and failed exports appear in the import history.
  Completed items from partial exports can still be stored. An unexpected
  storage failure rolls back the whole import. The interface reports the
  error, and no partial import remains in the database.
- Exports without a recorded analysis timestamp retain a blank analysis
  date. The import date is recorded separately. Dates in the registry use
  the date from the export's `captured_at_utc` value when present.

## Query and compare

**Analyses** lets you reopen a historical run with its recorded settings,
filter measurements, and download the selected image or object rows for
pandas. Specimen summaries reuse the Batch Analytics grouping rules.
Comparisons stay within a marker and compatibility cohort.

The joined `registry_images` view exposes measurement columns without
original local paths. Use bound parameters in Python or substitute an
experiment's values in a local SQL client.

```sql
SELECT specimen_id, animal_id, marker, roi_area_um2, object_count,
       count_density_per_mm2, analysis_config_id
FROM registry_images
WHERE marker = :marker AND cohort_id = :cohort_id
ORDER BY animal_id, specimen_id, item_id;
```

```sql
SELECT i.source_sha256, i.series, i.position, i.time, i.z,
       i.marker, o.label_id, o.area_pixels, o.area_um2
FROM object_measurements AS o
JOIN registry_images AS i USING (item_id, marker)
WHERE i.animal_id = :animal_id
ORDER BY i.item_id, i.marker, o.label_id;
```

```sql
SELECT h.imported_at, o.export_name, o.export_item, o.status, o.message
FROM import_history AS h
JOIN import_outcomes AS o USING (import_id)
WHERE o.status IN ('failed', 'invalid', 'conflict')
ORDER BY h.import_id DESC, o.outcome_id;
```

## Scope and privacy

Comparable cohorts control for recorded settings and calibration.
Exposure, tissue sampling, staining quality, and algorithm revisions
missing from the original provenance still require scientific review.
Uncalibrated data have no physical count density. Multiple fields or
specimens from one animal remain repeated observations. The registry
stores measurements and provenance, while raw images, overlays, and
benchmark reference scores stay in their original files.

The database and its import log may contain local paths and specimen
identifiers. Keep the database outside version control and review
downloaded CSVs before external use. This local workflow has no network
service or shared editing. Large registries may need pagination and
streamed exports in a future version.
