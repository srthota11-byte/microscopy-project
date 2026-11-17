"""Local descriptive analytics over existing LabLens multichannel exports."""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from microscopy_benchmark.panels import AnalysisSettings, PanelConfig

SCHEMA_VERSION = 1
SPECIMEN_METADATA = ["specimen_id", "animal_id", "group", "region", "staining_batch"]
MANIFEST_COLUMNS = ["source_sha256", *SPECIMEN_METADATA]
PLANE = ("series", "position", "time", "z")
INTENSITIES = ["raw_mean", "raw_integrated", "corrected_mean", "corrected_integrated"]
IMAGE_COLUMNS = [
    "marker", "roles", "object_count", "roi_pixels", "positive_pixels", "positive_fraction",
    "positive_area_um2", "native_min", "native_max", "background", "background_estimator",
    "saturation_fraction", "empty_mask", "algorithm", "threshold_native", "detection_evidence",
    "connectivity", *INTENSITIES,
]
OBJECT_COLUMNS = [
    "marker", "label_id", "object_type", "area_pixels", "area_um2", "centroid_y", "centroid_x",
    "touches_roi_border", *INTENSITIES,
]
CONTEXT_COLUMNS = [
    "record_id", "image_id", "run_id", "run_path", "item_id", "source_path", "source_sha256",
    *PLANE, "z_relative_um", "native_width", "native_height",
    "pixel_size_x_um", "pixel_size_y_um", "z_step_um", "roi_json",
    "dtype", "significant_bits", "objective", "analysis_config_id", "cohort_id",
    *SPECIMEN_METADATA,
]
IMAGE_EXPORT_COLUMNS = [
    *CONTEXT_COLUMNS, "channel", "channel_name", *IMAGE_COLUMNS,
    "roi_area_um2", "count_density_per_mm2",
    "qc_flags",
]
OBJECT_EXPORT_COLUMNS = [*CONTEXT_COLUMNS, "channel", "channel_name", *OBJECT_COLUMNS]
QC_COLUMNS = ["run_path", "item_id", "source_path", "record_id", "status", "message"]
SPECIMEN_KEYS = [*SPECIMEN_METADATA, "cohort_id", "marker", "channel"]
SPECIMEN_COLUMNS = [
    *SPECIMEN_KEYS, "field_count", "source_count", "sampled_object_count", "sampled_roi_pixels",
    "sampled_positive_pixels", "sampled_roi_area_um2", "mean_objects_per_field",
    "positive_fraction", "count_density_per_mm2",
]
AGGREGATION_RULES = (
    "One measurement per source checksum and plane within a compatibility cohort. "
    "Specimen rows sum sampled counts and ROI pixels within marker, cohort, region and batch. "
    "Positive fraction is total positive pixels divided by total ROI pixels. "
    "Density is summed count divided by summed calibrated ROI area in mm². "
    "Fields and specimens sharing an animal ID are repeated observations."
)


@dataclass
class BatchResult:
    images: pd.DataFrame
    objects: pd.DataFrame
    specimens: pd.DataFrame
    qc: pd.DataFrame
    runs: list[dict]


@dataclass
class _Case:
    context: dict
    images: pd.DataFrame
    objects: pd.DataFrame
    flags: list[str]
    digest: str


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _checksum(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("source_sha256 must be a 64-character SHA-256")
    return value.lower()


def _manifest(path: Path | None) -> dict:
    if path is None:
        return {}
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if set(MANIFEST_COLUMNS) - set(table):
        raise ValueError(f"Manifest requires columns {', '.join(MANIFEST_COLUMNS)}")
    table = table[MANIFEST_COLUMNS].apply(lambda column: column.str.strip())
    if table.eq("").any().any():
        raise ValueError("Manifest contains blank required fields")
    table["source_sha256"] = table["source_sha256"].map(_checksum)
    if table["source_sha256"].duplicated().any():
        raise ValueError("Manifest contains duplicate source_sha256 values")
    if (table.groupby("specimen_id")[["animal_id", "group"]].nunique() > 1).any().any():
        raise ValueError("Each specimen must map to one animal and group")
    if (table.groupby("animal_id")["group"].nunique() > 1).any():
        raise ValueError("Each animal must map to one experimental group")
    return table.set_index("source_sha256").to_dict("index")


def _export_file(root: Path, name: str) -> Path:
    path = root / name
    if path.is_symlink():
        raise ValueError(f"Export file must not be a symbolic link: {name}")
    return path


def _read_json(root: Path, name: str) -> dict:
    data = json.loads(_export_file(root, name).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{name} must contain a JSON object")
    return data


def _read_csv(raw: bytes, columns: list[str], *, allow_empty=False) -> pd.DataFrame:
    # The current exporter writes a single newline when no objects were detected.
    if allow_empty and not raw.strip():
        return pd.DataFrame(columns=columns)
    table = pd.read_csv(
        io.BytesIO(raw), dtype={"marker": str}, keep_default_na=False, na_values=[""]
    )
    missing = set(columns) - set(table)
    if missing:
        raise ValueError(f"CSV missing columns: {', '.join(sorted(missing))}")
    return table[columns].copy()


def _numeric(table: pd.DataFrame, column: str, *, minimum=0, integer=False) -> None:
    values = pd.to_numeric(table[column], errors="coerce").astype(float)
    if not np.isfinite(values).all() or (values < minimum).any():
        raise ValueError(f"{column} contains a missing or invalid measurement")
    if integer and not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{column} must contain integers")
    table[column] = values.astype("int64") if integer else values


def _check_area(table: pd.DataFrame, column: str, pixels: str, scale: float) -> None:
    if np.isnan(scale):
        if table[column].notna().any():
            raise ValueError(f"{column} has physical units but XY calibration is missing")
    else:
        _numeric(table, column)
        if not np.allclose(table[column], table[pixels] * scale, rtol=1e-7, atol=1e-10):
            raise ValueError(f"{column} disagrees with exported XY calibration")


def _case_context(root, item, meta, settings, config_id, manifest):
    source = meta["metadata"]
    sha = _checksum(meta["sha256"])
    if not source["path"] or source["path"] != item["source"]:
        raise ValueError("Source path does not match status.json")
    selection = {axis: meta["selection"][axis] for axis in PLANE}
    sizes = source["sizes"]
    for axis, dimension in (("series", None), ("position", "P"), ("time", "T"), ("z", "Z")):
        index = selection[axis]
        if type(index) is not int or index < 0 or (dimension and index >= sizes[dimension]):
            raise ValueError(f"Invalid {axis} index")
    if selection["series"] != source["series"] or selection["z"] != item["z"]:
        raise ValueError("Plane selection disagrees with status or acquisition metadata")
    width, height = sizes["X"], sizes["Y"]
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("Invalid native image dimensions")
    roi = settings.roi
    if roi and (roi.x1 > width or roi.y1 > height):
        raise ValueError("Analysis ROI exceeds the native plane")
    roi_pixels = (roi.x1 - roi.x0) * (roi.y1 - roi.y0) if roi else width * height
    xy = source["pixel_size_um"]
    if xy is not None:
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or (xy <= 0).any():
            raise ValueError("XY calibration must contain two positive µm/pixel values")
    z_step = source["z_step_um"]
    z_relative = meta["z_relative_um"]
    if z_step is None:
        if z_relative is not None:
            raise ValueError("Relative Z distance requires Z calibration")
    elif (
        not np.isfinite(z_step) or z_step <= 0 or z_relative is None
        or not np.isclose(z_relative, selection["z"] * z_step)
    ):
        raise ValueError("Relative Z distance disagrees with Z calibration")
    bits = source["significant_bits"]
    if bits is not None and (type(bits) is not int or not 1 <= bits <= 64):
        raise ValueError("Invalid significant bit depth")
    image_id = _digest([sha, selection])
    record_id = _digest([str(root), item["directory"]])
    return {
        "record_id": record_id,
        "image_id": image_id,
        "run_id": root.name,
        "run_path": str(root),
        "item_id": item["directory"],
        "source_path": source["path"],
        "source_sha256": sha,
        **selection,
        "z_relative_um": z_relative,
        "native_width": width,
        "native_height": height,
        "pixel_size_x_um": float(xy[0]) if xy is not None else None,
        "pixel_size_y_um": float(xy[1]) if xy is not None else None,
        "z_step_um": z_step,
        "roi_json": json.dumps(settings.model_dump(mode="json")["roi"], sort_keys=True),
        "dtype": source["dtype"],
        "significant_bits": bits,
        "objective": source["objective"],
        "analysis_config_id": config_id,
        **manifest.get(sha, dict.fromkeys(SPECIMEN_METADATA)),
    }, roi_pixels


def _measurements(images, objects, channels, roi_pixels, scale):
    if images["marker"].duplicated().any() or set(images["marker"]) != set(channels):
        raise ValueError("Image summaries must match the assigned markers exactly once")
    if not set(objects["marker"]) <= set(channels):
        raise ValueError("Objects reference unknown markers")
    for column, minimum in (("object_count", 0), ("positive_pixels", 0), ("roi_pixels", 1)):
        _numeric(images, column, minimum=minimum, integer=True)
    _numeric(images, "positive_fraction")
    if (
        (images["roi_pixels"] != roi_pixels).any()
        or (images["positive_pixels"] > roi_pixels).any()
        or not np.allclose(images["positive_fraction"], images["positive_pixels"] / roi_pixels)
    ):
        raise ValueError("Positive pixels or fraction disagree with the exported ROI")
    for column in ("label_id", "area_pixels"):
        _numeric(objects, column, minimum=1, integer=True)
    for column in ("centroid_x", "centroid_y"):
        _numeric(objects, column)
    if objects.duplicated(["marker", "label_id"]).any():
        raise ValueError("Duplicate object label ID within marker")
    counts = objects.groupby("marker")["area_pixels"].agg(["size", "sum"])
    expected = counts.reindex(images["marker"], fill_value=0)
    if (
        not np.array_equal(expected["size"], images["object_count"])
        or not np.array_equal(expected["sum"], images["positive_pixels"])
    ):
        raise ValueError("Object counts or areas disagree with image summaries")
    _check_area(images, "positive_area_um2", "positive_pixels", scale)
    _check_area(objects, "area_um2", "area_pixels", scale)
    for table in (images, objects):
        table["channel"] = table["marker"].map(channels)


def _load_case(root, item, panel, settings, config_id, manifest):
    item_id = item["directory"]
    if not re.fullmatch(r"image-[0-9]{4,}", item_id):
        raise ValueError("Unexpected export item directory")
    case = root / item_id
    if case.is_symlink():
        raise ValueError("Export item directory must not be a symbolic link")
    meta = _read_json(case, "input.json")
    context, roi_pixels = _case_context(root, item, meta, settings, config_id, manifest)
    channels = {m.name: m.channel for m in panel.markers if m.channel is not None}
    if not channels or max(channels.values()) >= meta["metadata"]["sizes"]["C"]:
        raise ValueError("Panel assigns a channel outside the acquired image")
    image_bytes = _export_file(case, "image-summary.csv").read_bytes()
    object_bytes = _export_file(case, "objects.csv").read_bytes()
    images = _read_csv(image_bytes, IMAGE_COLUMNS)
    objects = _read_csv(object_bytes, OBJECT_COLUMNS, allow_empty=True)
    scale = (
        np.nan if context["pixel_size_x_um"] is None
        else context["pixel_size_x_um"] * context["pixel_size_y_um"]
    )
    if context["pixel_size_x_um"] is not None and (not np.isfinite(scale) or scale <= 0):
        raise ValueError("Invalid physical area per pixel")
    _measurements(images, objects, channels, roi_pixels, scale)
    channel_names = meta["metadata"]["channel_names"]
    if not isinstance(channel_names, list) or not all(isinstance(n, str) for n in channel_names):
        raise ValueError("Acquisition channel names must be a list of strings")
    for table in (images, objects):
        table["channel_name"] = table["channel"].map(dict(enumerate(channel_names)))
    flags = []
    if np.isnan(scale):
        flags.append("missing_calibration")
    if context["specimen_id"] is None:
        flags.append("missing_manifest")
    if not panel.mapping_confirmed:
        flags.append("unconfirmed_channel_mapping")
    if settings.nuclei_method == "stardist":
        flags.append("unverified_model_identity")
    if any(
        not np.isfinite(table[INTENSITIES].apply(pd.to_numeric, errors="coerce")).all().all()
        for table in (images, objects)
    ):
        flags.append("missing_or_invalid_intensity")
    if images["algorithm"].isna().any():
        raise ValueError("Missing segmentation algorithm")
    context["cohort_id"] = _digest([
        config_id, context["pixel_size_x_um"], context["pixel_size_y_um"], context["z_step_um"],
        context["objective"], context["dtype"], context["significant_bits"],
        context["series"], context["time"], context["z"], channel_names,
        dict(zip(images["marker"], images["algorithm"], strict=True)),
        context["image_id"] if np.isnan(scale) else None,
        context["record_id"] if settings.nuclei_method == "stardist" else None,
    ])
    images["roi_area_um2"] = images["roi_pixels"] * scale
    images["count_density_per_mm2"] = images["object_count"] * 1e6 / images["roi_area_um2"]
    digest = _digest([hashlib.sha256(raw).hexdigest() for raw in (image_bytes, object_bytes)])
    return _Case(context, images, objects, flags, digest)


def summarize_specimens(images: pd.DataFrame) -> pd.DataFrame:
    """Pool compatible sampled fields within each specimen and retain animal identity."""
    rows = images.dropna(subset=SPECIMEN_METADATA)
    if rows.empty:
        return pd.DataFrame(columns=SPECIMEN_COLUMNS)
    result = rows.groupby(SPECIMEN_KEYS, as_index=False).agg(
        field_count=("image_id", "nunique"),
        source_count=("source_sha256", "nunique"),
        sampled_object_count=("object_count", "sum"),
        sampled_roi_pixels=("roi_pixels", "sum"),
        sampled_positive_pixels=("positive_pixels", "sum"),
        sampled_roi_area_um2=("roi_area_um2", lambda values: values.sum(min_count=1)),
        mean_objects_per_field=("object_count", "mean"),
    )
    result["positive_fraction"] = result["sampled_positive_pixels"] / result["sampled_roi_pixels"]
    result["count_density_per_mm2"] = (
        result["sampled_object_count"] * 1e6 / result["sampled_roi_area_um2"]
    )
    return result[SPECIMEN_COLUMNS]


def load_batch(run_paths, manifest_path: Path | None = None) -> BatchResult:
    """Import run directories without reading or resolving the original source images."""
    manifest = _manifest(manifest_path)
    cases = defaultdict(list)
    qc, runs = [], []
    seen_roots = set()
    for root in map(lambda path: Path(path).resolve(), run_paths):
        origin = {"run_path": str(root), "item_id": None, "source_path": None, "record_id": None}
        if root in seen_roots:
            qc.append(origin | {"status": "duplicate", "message": "Repeated run directory"})
            continue
        seen_roots.add(root)
        try:
            status = _read_json(root, "status.json")
            if status["status"] not in {"complete", "partial", "failed"}:
                raise ValueError("Run is still running or its status is unknown")
            items = status["items"]
            if not items or len({item["directory"] for item in items}) != len(items):
                raise ValueError("Missing or duplicate item directories in status.json")
            if any(item["status"] not in {"complete", "failed"} for item in items):
                raise ValueError("Run contains items with incomplete or unknown status")
            successes = sum(item["status"] == "complete" for item in items)
            expected = (
                "complete" if successes == len(items) else "partial" if successes else "failed"
            )
            if status["status"] != expected:
                raise ValueError("Run status disagrees with its item statuses")
            provenance = _read_json(root, "provenance.json")
            panel = PanelConfig.model_validate(provenance["panel"])
            settings = AnalysisSettings.model_validate(provenance["settings"])
            versions = provenance["versions"]
            if not isinstance(versions, dict) or not versions:
                raise ValueError("Missing software version provenance")
            config_id = _digest([
                panel.model_dump(mode="json"), settings.model_dump(mode="json"), versions,
                provenance["execution_mode"], provenance["validation_status"],
            ])
        except (OSError, KeyError, ValueError, TypeError) as error:
            qc.append(origin | {"status": "invalid", "message": str(error)})
            continue
        runs.append({
            "run_path": str(root), "run_id": root.name, "status": status["status"],
            "analysis_config_id": config_id, "provenance": provenance,
        })
        for item in items:
            item_origin = origin | {"item_id": item["directory"], "source_path": item.get("source")}
            if item["status"] == "failed":
                qc.append(item_origin | {"status": "failed", "message": item.get("error", "")})
                continue
            try:
                case = _load_case(root, item, panel, settings, config_id, manifest)
            except (OSError, KeyError, ValueError, TypeError, OverflowError) as error:
                qc.append(item_origin | {"status": "invalid", "message": str(error)})
                continue
            cases[case.context["image_id"], case.context["cohort_id"]].append(case)

    accepted = []
    for candidates in cases.values():
        conflict = len({case.digest for case in candidates}) > 1
        for index, case in enumerate(candidates):
            if conflict:
                status, message = "conflict", "Same field and cohort have different CSV content"
            elif index:
                status, message = "duplicate", "Same field, cohort, and CSV content already loaded"
            else:
                status, message = "included", ""
                accepted.append(case)
            qc.append({key: case.context[key] for key in QC_COLUMNS[:4]} | {
                "status": status, "message": message,
            })

    calibrations = {(case.context["pixel_size_x_um"], case.context["pixel_size_y_um"])
                    for case in accepted}
    configurations = {case.context["analysis_config_id"] for case in accepted}
    field_cohorts = defaultdict(set)
    for case in accepted:
        field_cohorts[case.context["image_id"]].add(case.context["cohort_id"])
    for case in accepted:
        flags = case.flags.copy()
        if len(calibrations) > 1:
            flags.append("different_calibration")
        if len(configurations) > 1:
            flags.append("different_analysis_config")
        if len(field_cohorts[case.context["image_id"]]) > 1:
            flags.append("field_in_multiple_cohorts")
        row_flags = pd.Series(";".join(flags), index=case.images.index)
        for condition, name in (
            (case.images["object_count"].eq(0), "empty_mask"),
            (pd.to_numeric(case.images["saturation_fraction"], errors="coerce").gt(0), "saturated"),
        ):
            row_flags.loc[condition] = (row_flags.loc[condition] + ";" + name).str.strip(";")
        case.images["qc_flags"] = row_flags

    images = pd.concat(
        [case.images.assign(**case.context) for case in accepted], ignore_index=True
    )[IMAGE_EXPORT_COLUMNS] if accepted else pd.DataFrame(columns=IMAGE_EXPORT_COLUMNS)
    nonempty_objects = [case.objects.assign(**case.context) for case in accepted
                        if not case.objects.empty]
    objects = (
        pd.concat(nonempty_objects, ignore_index=True)[OBJECT_EXPORT_COLUMNS]
        if nonempty_objects else pd.DataFrame(columns=OBJECT_EXPORT_COLUMNS)
    )
    return BatchResult(
        images, objects, summarize_specimens(images), pd.DataFrame(qc, columns=QC_COLUMNS), runs
    )
