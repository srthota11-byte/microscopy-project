"""Local, transactional storage for validated Batch Analytics results."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from microscopy_benchmark.batch_analytics import IMAGE_COLUMNS, OBJECT_COLUMNS, PLANE, BatchResult

REGISTRY_VERSION = 1
APPLICATION_ID = 0x4C41424C  # LABL
IMAGE_VALUES = [name for name in IMAGE_COLUMNS if name != "marker"] + [
    "roi_area_um2", "count_density_per_mm2",
]
OBJECT_VALUES = [name for name in OBJECT_COLUMNS if name not in {"marker", "label_id"}]
ITEM_METADATA = [
    "z_relative_um", "native_width", "native_height", "pixel_size_x_um", "pixel_size_y_um",
    "z_step_um", "roi_json", "dtype", "significant_bits", "objective",
]
QC_FLAGS = {"missing_manifest", "different_calibration", "different_analysis_config",
            "field_in_multiple_cohorts"}


def _measure_columns(names):
    integers = {"object_count", "roi_pixels", "positive_pixels", "empty_mask", "connectivity",
                "area_pixels", "touches_roi_border"}
    text = {"roles", "background_estimator", "algorithm", "detection_evidence", "object_type"}
    return ", ".join(
        f"{name} {'INTEGER' if name in integers else 'TEXT' if name in text else 'REAL'}"
        for name in names
    )


_SCHEMA = f"""
CREATE TABLE experimental_groups (name TEXT PRIMARY KEY NOT NULL);
CREATE TABLE animals (
    animal_id TEXT PRIMARY KEY NOT NULL,
    group_name TEXT NOT NULL REFERENCES experimental_groups(name)
);
CREATE TABLE specimens (
    specimen_id TEXT PRIMARY KEY NOT NULL,
    animal_id TEXT NOT NULL REFERENCES animals(animal_id)
);
CREATE TABLE brain_regions (name TEXT PRIMARY KEY NOT NULL);
CREATE TABLE acquisitions (
    source_sha256 TEXT PRIMARY KEY NOT NULL CHECK(length(source_sha256) = 64),
    specimen_id TEXT REFERENCES specimens(specimen_id),
    region TEXT REFERENCES brain_regions(name),
    staining_batch TEXT
);
CREATE TABLE image_planes (
    image_id TEXT PRIMARY KEY NOT NULL,
    source_sha256 TEXT NOT NULL REFERENCES acquisitions(source_sha256),
    series INTEGER NOT NULL CHECK(series >= 0),
    position INTEGER NOT NULL CHECK(position >= 0),
    time INTEGER NOT NULL CHECK(time >= 0),
    z INTEGER NOT NULL CHECK(z >= 0),
    UNIQUE(source_sha256, series, position, time, z),
    UNIQUE(image_id, source_sha256)
);
CREATE TABLE acquisition_channels (
    source_sha256 TEXT NOT NULL REFERENCES acquisitions(source_sha256),
    channel INTEGER NOT NULL CHECK(channel >= 0),
    PRIMARY KEY(source_sha256, channel)
);
CREATE TABLE analysis_configurations (
    config_id TEXT PRIMARY KEY NOT NULL,
    settings_json TEXT NOT NULL,
    panel_json TEXT NOT NULL,
    versions_json TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    validation_status TEXT NOT NULL
);
CREATE TABLE analysis_runs (
    run_id TEXT PRIMARY KEY NOT NULL,
    export_name TEXT NOT NULL,
    config_id TEXT NOT NULL REFERENCES analysis_configurations(config_id),
    export_status TEXT NOT NULL CHECK(export_status IN ('complete', 'partial')),
    analysis_date TEXT,
    provenance_json TEXT NOT NULL
);
CREATE TABLE analysis_items (
    item_id INTEGER PRIMARY KEY,
    scope_key TEXT NOT NULL UNIQUE,
    measurement_hash TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES analysis_runs(run_id),
    export_item TEXT NOT NULL,
    image_id TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    source_path TEXT NOT NULL,
    cohort_id TEXT NOT NULL,
    z_relative_um REAL, native_width INTEGER NOT NULL, native_height INTEGER NOT NULL,
    pixel_size_x_um REAL, pixel_size_y_um REAL, z_step_um REAL, roi_json TEXT NOT NULL,
    dtype TEXT NOT NULL, significant_bits INTEGER, objective TEXT,
    FOREIGN KEY(image_id, source_sha256) REFERENCES image_planes(image_id, source_sha256),
    UNIQUE(run_id, export_item),
    UNIQUE(item_id, source_sha256)
);
CREATE TABLE image_measurements (
    item_id INTEGER NOT NULL,
    source_sha256 TEXT NOT NULL,
    marker TEXT NOT NULL,
    channel INTEGER NOT NULL,
    channel_name TEXT,
    qc_flags TEXT NOT NULL,
    {_measure_columns(IMAGE_VALUES)},
    PRIMARY KEY(item_id, marker),
    UNIQUE(item_id, channel),
    FOREIGN KEY(item_id, source_sha256) REFERENCES analysis_items(item_id, source_sha256),
    FOREIGN KEY(source_sha256, channel) REFERENCES acquisition_channels(source_sha256, channel)
);
CREATE TABLE object_measurements (
    item_id INTEGER NOT NULL,
    marker TEXT NOT NULL,
    label_id INTEGER NOT NULL CHECK(label_id > 0),
    {_measure_columns(OBJECT_VALUES)},
    PRIMARY KEY(item_id, marker, label_id),
    FOREIGN KEY(item_id, marker) REFERENCES image_measurements(item_id, marker)
);
CREATE TABLE import_history (
    import_id INTEGER PRIMARY KEY,
    imported_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE TABLE import_outcomes (
    outcome_id INTEGER PRIMARY KEY,
    import_id INTEGER NOT NULL REFERENCES import_history(import_id),
    export_name TEXT,
    export_item TEXT,
    item_id INTEGER REFERENCES analysis_items(item_id),
    status TEXT NOT NULL
        CHECK(status IN ('inserted', 'duplicate', 'conflict', 'failed', 'invalid')),
    message TEXT NOT NULL
);
CREATE INDEX idx_acquisitions_specimen ON acquisitions(specimen_id);
CREATE INDEX idx_acquisitions_region ON acquisitions(region);
CREATE INDEX idx_specimens_animal ON specimens(animal_id);
CREATE INDEX idx_animals_group ON animals(group_name);
CREATE INDEX idx_runs_date ON analysis_runs(analysis_date);
CREATE INDEX idx_items_image ON analysis_items(image_id);
CREATE INDEX idx_items_cohort ON analysis_items(cohort_id);
CREATE INDEX idx_images_marker ON image_measurements(marker);
CREATE INDEX idx_outcomes_import ON import_outcomes(import_id);
CREATE VIEW registry_images AS
SELECT i.item_id, p.image_id, p.source_sha256, p.series, p.position, p.time, p.z,
       r.run_id, r.export_name, i.export_item, r.analysis_date, r.config_id AS analysis_config_id,
       i.cohort_id, {", ".join("i." + name for name in ITEM_METADATA)},
       a.specimen_id, s.animal_id, n.group_name AS "group", a.region, a.staining_batch,
       m.marker, m.channel, m.channel_name,
       CASE WHEN a.specimen_id IS NULL
            THEN trim(m.qc_flags || ';missing_manifest', ';') ELSE m.qc_flags END AS qc_flags,
       {", ".join("m." + name for name in IMAGE_VALUES)}
FROM image_measurements m
JOIN analysis_items i ON i.item_id = m.item_id
JOIN image_planes p ON p.image_id = i.image_id
JOIN analysis_runs r ON r.run_id = i.run_id
JOIN acquisitions a ON a.source_sha256 = p.source_sha256
LEFT JOIN specimens s ON s.specimen_id = a.specimen_id
LEFT JOIN animals n ON n.animal_id = s.animal_id;
"""


def _version(db):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    application = db.execute("PRAGMA application_id").fetchone()[0]
    if application == APPLICATION_ID and version == REGISTRY_VERSION:
        return version
    if application not in (0, APPLICATION_ID):
        raise ValueError("This database is not a LabLens registry")
    if version != 0 or application != 0:
        raise ValueError(f"Unsupported LabLens registry schema version {version}")
    return version


@contextmanager
def open_registry(path: Path):
    """Open a local registry and migrate an empty SQLite file to the current schema."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    try:
        db.execute("PRAGMA foreign_keys = ON")
        if _version(db) == 0:
            with db:
                db.execute("BEGIN IMMEDIATE")
                if _version(db) == 0:
                    used = db.execute(
                        "SELECT 1 FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' LIMIT 1"
                    ).fetchone()
                    if used:
                        raise ValueError("This database is not an empty LabLens registry")
                    for statement in _SCHEMA.split(";\n"):
                        if statement.strip():
                            db.execute(statement)
                    db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
                    db.execute(f"PRAGMA user_version = {REGISTRY_VERSION}")
        yield db
    finally:
        db.close()


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _plain(value):
    if pd.isna(value):
        return None
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _records(table, columns):
    return [
        {name: _plain(value) for name, value in zip(columns, row, strict=True)}
        for row in table[columns].itertuples(index=False, name=None)
    ]


def _insert(db, table, values, *, ignore_key=None):
    # Table and column identifiers are supplied by this module, never by UI input.
    sql = (
        f"INSERT INTO {table} ({', '.join(values)}) VALUES "
        f"({', '.join('?' for _ in values)})"
    )
    if ignore_key:
        sql += f" ON CONFLICT({ignore_key}) DO NOTHING"
    return db.execute(sql, tuple(values.values())).lastrowid


class _Conflict(ValueError):
    pass


def _associate_specimen(db, context):
    specimen, animal = context["specimen_id"], context["animal_id"]
    if specimen is None:
        return
    associations = (specimen, context["region"], context["staining_batch"])
    existing = db.execute(
        "SELECT specimen_id, region, staining_batch FROM acquisitions WHERE source_sha256 = ?",
        (context["source_sha256"],),
    ).fetchone()
    if existing[0] is not None and existing != associations:
        raise _Conflict("Source already has different specimen, region or batch metadata")
    group = context["group"]
    _insert(db, "experimental_groups", {"name": group}, ignore_key="name")
    _insert(db, "animals", {"animal_id": animal, "group_name": group}, ignore_key="animal_id")
    stored_group = db.execute(
        "SELECT group_name FROM animals WHERE animal_id = ?", (animal,)
    ).fetchone()[0]
    if stored_group != group:
        raise _Conflict("Animal already belongs to a different experimental group")
    _insert(db, "specimens", {
        "specimen_id": specimen, "animal_id": animal,
    }, ignore_key="specimen_id")
    if db.execute(
        "SELECT animal_id FROM specimens WHERE specimen_id = ?", (specimen,)
    ).fetchone()[0] != animal:
        raise _Conflict("Specimen already belongs to a different animal")
    _insert(db, "brain_regions", {"name": context["region"]}, ignore_key="name")
    db.execute(
        "UPDATE acquisitions SET specimen_id=?, region=?, staining_batch=? "
        "WHERE source_sha256=? AND specimen_id IS NULL",
        (*associations, context["source_sha256"]),
    )


def _store_run(db, run, run_id):
    prov = run["provenance"]
    config_id = run["analysis_config_id"]
    _insert(db, "analysis_configurations", {
        "config_id": config_id, "settings_json": _json(prov["settings"]),
        "panel_json": _json(prov["panel"]), "versions_json": _json(prov["versions"]),
        "execution_mode": prov["execution_mode"], "validation_status": prov["validation_status"],
    }, ignore_key="config_id")
    captured = prov.get("captured_at_utc")
    analysis_date = datetime.fromisoformat(captured).date().isoformat() if captured else None
    _insert(db, "analysis_runs", {
        "run_id": run_id, "export_name": run["run_id"], "config_id": config_id,
        "export_status": run["status"], "analysis_date": analysis_date,
        "provenance_json": _json(prov),
    }, ignore_key="run_id")


def _store_item(db, run, run_id, scope_key, cohort_id, context, images, objects, measurement_hash):
    sha = context["source_sha256"]
    _insert(db, "acquisitions", {"source_sha256": sha}, ignore_key="source_sha256")
    _associate_specimen(db, context)
    prior = db.execute(
        "SELECT item_id, measurement_hash FROM analysis_items WHERE scope_key = ?", (scope_key,)
    ).fetchone()
    if prior:
        if prior[1] != measurement_hash:
            raise _Conflict(
                "Existing analysis for this field and cohort has different measurements"
            )
        return "duplicate", "Matching field, cohort and measurements already stored", prior[0]

    _store_run(db, run, run_id)
    _insert(db, "image_planes", {
        "image_id": context["image_id"], "source_sha256": sha,
        **{axis: context[axis] for axis in PLANE},
    }, ignore_key="image_id")
    item_id = _insert(db, "analysis_items", {
        "run_id": run_id, "export_item": context["item_id"],
        "scope_key": scope_key, "measurement_hash": measurement_hash,
        "source_sha256": sha, "source_path": context["source_path"],
        "image_id": context["image_id"], "cohort_id": cohort_id,
        **{name: context[name] for name in ITEM_METADATA},
    })
    for image in images:
        _insert(db, "acquisition_channels", {
            "source_sha256": sha, "channel": image["channel"],
        }, ignore_key="source_sha256, channel")
        _insert(db, "image_measurements", {"item_id": item_id, "source_sha256": sha, **image})
    if objects:
        fields = ["item_id", "marker", "label_id", *OBJECT_VALUES]
        placeholders = ", ".join("?" for _ in fields)
        db.executemany(
            f"INSERT INTO object_measurements ({', '.join(fields)}) VALUES ({placeholders})",
            ((item_id, *(row[field] for field in fields[1:])) for row in objects),
        )
    return "inserted", "", item_id


def _run_keys(runs, records):
    items = defaultdict(list)
    for rows in records.values():
        first = rows.iloc[0]
        items[first["run_path"]].append([
            first["item_id"], first["image_id"],
            [_plain(first[name]) for name in ITEM_METADATA],
            _records(rows, ["marker", "channel", "channel_name", "algorithm"]),
        ])
    return {
        path: _hash([runs[path]["provenance"], sorted(cases, key=lambda case: case[0])])
        for path, cases in items.items()
    }


def import_batch(db: sqlite3.Connection, batch: BatchResult) -> dict[str, int]:
    """Persist one validated BatchResult and its QC records in a single transaction."""
    runs = {run["run_path"]: run for run in batch.runs}
    object_groups = {
        key: table.sort_values(["marker", "label_id"])
        for key, table in batch.objects.groupby("record_id", sort=False)
    }
    images_by_record = {
        key: table.sort_values("marker")
        for key, table in batch.images.groupby("record_id", sort=False)
    }
    # The same folder exported under another local name still has the same identity.
    run_keys = _run_keys(runs, images_by_record)
    counts = Counter()
    with db:
        db.execute("BEGIN IMMEDIATE")
        import_id = db.execute("INSERT INTO import_history DEFAULT VALUES").lastrowid
        for row in batch.qc.to_dict("records"):
            status, message = row["status"], row["message"]
            item_id = None
            if status == "included":
                records = images_by_record[row["record_id"]]
                context = {key: _plain(value) for key, value in records.iloc[0].items()}
                images = _records(records, ["marker", "channel", "channel_name", *IMAGE_VALUES])
                for image, flags in zip(images, records["qc_flags"], strict=True):
                    image["qc_flags"] = ";".join(
                        name for name in flags.split(";") if name and name not in QC_FLAGS
                    )
                objects = _records(
                    object_groups.get(row["record_id"], batch.objects.iloc[:0]), OBJECT_COLUMNS
                )
                run = runs[row["run_path"]]
                run_id = run_keys[row["run_path"]]
                cohort_id = context["cohort_id"]
                if "unverified_model_identity" in records.iloc[0]["qc_flags"]:
                    cohort_id = _hash([context["analysis_config_id"], context["image_id"], run_id])
                scope = _hash([context["image_id"], cohort_id])
                db.execute("SAVEPOINT item_import")
                try:
                    status, message, item_id = _store_item(
                        db, run, run_id, scope, cohort_id, context, images, objects,
                        _hash([images, objects]),
                    )
                except _Conflict as error:
                    db.execute("ROLLBACK TO item_import")
                    status, message = "conflict", str(error)
                db.execute("RELEASE item_import")
            _insert(db, "import_outcomes", {
                "import_id": import_id, "export_name": Path(row["run_path"]).name,
                "export_item": _plain(row["item_id"]), "item_id": item_id,
                "status": status, "message": message,
            })
            counts[status] += 1
    return dict(counts)


_FILTER_COLUMNS = {
    "marker": "marker", "animal_id": "animal_id", "group": '"group"', "region": "region",
    "analysis_date": "analysis_date", "cohort_id": "cohort_id", "run_id": "run_id",
}


def _where(filters):
    clauses, values = [], []
    for key, value in filters.items():
        column = _FILTER_COLUMNS[key]
        if value is not None:
            clauses.append(f"i.{column} = ?")
            values.append(value)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), values


def query_images(db, **filters):
    where, parameters = _where(filters)
    return pd.read_sql_query(
        "SELECT i.* FROM registry_images i" + where + " ORDER BY i.item_id, i.channel",
        db, params=parameters,
    )


def query_objects(db, **filters):
    where, parameters = _where(filters)
    measures = ", ".join(f"o.{name}" for name in ("label_id", *OBJECT_VALUES))
    return pd.read_sql_query(
        "SELECT i.item_id, i.image_id, i.source_sha256, i.run_id, i.analysis_config_id, "
        "i.cohort_id, i.specimen_id, i.animal_id, i.\"group\", i.region, i.staining_batch, "
        "i.series, i.position, i.time, i.z, i.channel, i.channel_name, i.marker, "
        "i.pixel_size_x_um, i.pixel_size_y_um, i.roi_json, " + measures
        + " FROM object_measurements o JOIN registry_images i USING(item_id, marker)"
        + where + " ORDER BY i.item_id, i.channel, o.label_id",
        db, params=parameters,
    )
