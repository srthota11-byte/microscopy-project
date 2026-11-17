"""Immutable local exploratory runs; originals are never part of result bundles."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import shutil
import sys
import tempfile
import uuid
import zipfile
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

from microscopy_benchmark.measurements import analyze_plane
from microscopy_benchmark.panels import (
    AnalysisSettings,
    PanelConfig,
    display_scale,
    request_fingerprint,
)
from microscopy_benchmark.provenance import write_json_atomic
from microscopy_benchmark.volume_io import inspect_volume, read_plane


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_run(run_path: Path) -> bytes:
    root = Path(run_path).resolve()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                archive.write(path, path.relative_to(root).as_posix())
    return buffer.getvalue()


def verify_source_sha256(path, expected):
    """Refuse to attach a result to source bytes other than those analyzed."""
    try:
        current = _sha256(path)
    except OSError as error:
        raise ValueError(f"Source image is unavailable: {error}") from error
    if current != expected:
        raise ValueError("Source image changed since analysis. Analyze the plane again.")


def _require_self_contained_tiff(path):
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return
    with tifffile.TiffFile(path) as reader:
        metadata = reader.ome_metadata
    if not metadata:
        return
    ome = ET.fromstring(metadata)
    root_uuid = ome.get("UUID")
    for reference in ome.findall(".//{*}TiffData/{*}UUID"):
        local = (
            reference.text == root_uuid if root_uuid is not None
            else reference.get("FileName", "").lower() == path.name.lower()
        )
        if not local:
            raise ValueError("Selected-plane analysis requires a self-contained OME-TIFF.")
    if ome.find("{*}BinaryOnly") is not None:
        raise ValueError("Selected-plane analysis requires a self-contained OME-TIFF.")


def load_selected_plane(path, panel, selection):
    """Hash and decode the same private snapshot, bypassing the preview cache."""
    path = Path(path).resolve()
    with tempfile.TemporaryDirectory(prefix="lablens-plane-") as directory:
        snapshot = Path(directory) / path.name
        with path.open("rb") as source, snapshot.open("xb") as target:
            shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
        checksum = _sha256(snapshot)
        _require_self_contained_tiff(snapshot)
        info = inspect_volume(snapshot, series=selection["series"])
        channels = {
            marker.name: read_plane(snapshot, channel=marker.channel, **selection)
            for marker in panel.markers
            if marker.channel is not None
        }
        verify_source_sha256(path, checksum)
    return replace(info, path=path), channels, checksum


def _validate_output_root(output_root, sources):
    root = Path(output_root).resolve()
    if "frozen" in {part.lower() for part in root.parts}:
        raise ValueError("frozen outputs cannot contain prototype runs")
    if root.is_file() or root in sources:
        raise ValueError("output collides with source file")
    return root


def _start_run(root, panel, settings):
    destination = root / "exploratory" / f"multichannel-{uuid.uuid4().hex}"
    destination.mkdir(parents=True, exist_ok=False)
    versions = {
        package: importlib.metadata.version(package)
        for package in ("nd2", "numpy", "scikit-image", "tifffile")
    }
    write_json_atomic(
        destination / "provenance.json",
        {
            "panel": panel.model_dump(mode="json"),
            "settings": settings.model_dump(mode="json"),
            "execution_mode": "cpu",
            "command": list(sys.argv),
            "versions": versions,
            "validation_status": "experimental_unvalidated",
            "limitations": [
                "2D native plane; not volumetric",
                "signal regions are not validated cells",
                "spatial association does not establish uptake or interaction",
            ],
        },
    )
    return destination


def _write_plane(case, info, selection, checksum, panel, channels, result):
    assigned = [marker for marker in panel.markers if marker.channel is not None]
    metadata = asdict(info)
    metadata["path"] = str(info.path)
    write_json_atomic(
        case / "input.json",
        {
            "metadata": metadata,
            "sha256": checksum,
            "selection": selection,
            "z_relative_um": selection["z"] * info.z_step_um if info.z_step_um else None,
        },
    )
    pd.DataFrame(result["objects"]).to_csv(case / "objects.csv", index=False)
    pd.DataFrame(result["summaries"]).to_csv(case / "image-summary.csv", index=False)
    pd.DataFrame(result["associations"]).to_csv(case / "associations.csv", index=False)
    figure, axes = plt.subplots(
        1, len(assigned), figsize=(5 * len(assigned), 5), squeeze=False
    )
    try:
        for marker_index, marker in enumerate(assigned):
            labels = result["masks"][marker.name]
            tifffile.imwrite(case / f"marker-{marker_index}-labels.tif", labels)
            tifffile.imwrite(
                case / f"marker-{marker_index}-binary.tif", (labels > 0).astype("uint8")
            )
            axis = axes[0, marker_index]
            image = display_scale(channels[marker.name])
            axis.imshow(image, cmap="gray", vmin=0, vmax=1)
            from skimage.segmentation import find_boundaries

            edges = np.zeros((*labels.shape, 4))
            edges[find_boundaries(labels)] = (1, 0, 1, 1)
            axis.imshow(edges)
            scale = f"{info.pixel_size_um[0]:.4f} µm/px" if info.pixel_size_um else "pixels"
            axis.set_title(
                f"{marker.name} (provisional={not panel.mapping_confirmed})\n{scale}"
            )
            axis.set_axis_off()
        figure.tight_layout()
        figure.savefig(case / "qc.png", dpi=120)
    finally:
        plt.close(figure)


def export_selected_plane(
    info, selection, panel, settings, output_root, *,
    channels, result, fingerprint, source_sha256,
):
    """Save the displayed result and refuse to export a changed source."""
    start = perf_counter()
    source = info.path.resolve()
    root = _validate_output_root(output_root, [source])

    def check_source():
        verify_source_sha256(source, source_sha256)
        if request_fingerprint(source, selection, panel, settings) != fingerprint:
            raise ValueError("Source image or analysis settings changed. Analyze the plane again.")

    check_source()
    destination = _start_run(root, panel, settings)
    case = destination / "image-0000"
    item = {"source": str(source), "directory": case.name}
    try:
        case.mkdir()
        _write_plane(case, info, selection, source_sha256, panel, channels, result)
        check_source()
    except Exception as error:
        item.update(
            status="failed", error=f"{type(error).__name__}: {error}",
            elapsed_seconds=perf_counter() - start,
        )
        status_path = destination / "status.json"
        try:
            write_json_atomic(status_path, {"status": "failed", "items": [item]})
        except OSError as status_error:
            raise RuntimeError(
                f"{error}. Could not save failure details: {status_error}"
            ) from error
        raise RuntimeError(f"{error} (details in {status_path})") from error
    item.update(status="complete", z=selection["z"], elapsed_seconds=perf_counter() - start)
    write_json_atomic(destination / "status.json", {"status": "complete", "items": [item]})
    return destination


def run_multichannel(
    paths,
    panel: PanelConfig,
    settings: AnalysisSettings,
    output_root: Path,
    *,
    plane_policy="middle",
    z=0,
    time=0,
    position=0,
    series=0,
    model=None,
) -> Path:
    """Analyze one native plane per file; preserve independent failures in batch status."""
    sources = [Path(path).resolve() for path in paths]
    root = _validate_output_root(output_root, sources)
    if plane_policy not in {"middle", "index"}:
        raise ValueError("plane policy must be middle or index")
    if not sources:
        raise ValueError("select at least one source")
    if settings.nuclei_method == "stardist" and model is None:
        raise ValueError("explicit model loading required before StarDist run")
    destination = _start_run(root, panel, settings)
    status = {"status": "running", "items": []}
    write_json_atomic(destination / "status.json", status)
    for index, source in enumerate(sources):
        start = perf_counter()
        item = {"source": str(source), "directory": f"image-{index:04d}", "status": "running"}
        case = destination / item["directory"]
        case.mkdir()
        try:
            info = inspect_volume(source, series=series)
            resolved_z = info.sizes["Z"] // 2 if plane_policy == "middle" else z
            selection = {"z": resolved_z, "time": time, "position": position, "series": series}
            assigned = [m for m in panel.markers if m.channel is not None]
            checksum = _sha256(source)
            channels = {
                m.name: read_plane(source, channel=m.channel, **selection) for m in assigned
            }
            result = analyze_plane(
                channels,
                panel,
                settings,
                pixel_size_um=info.pixel_size_um,
                significant_bits=info.significant_bits,
                model=model,
            )
            _write_plane(case, info, selection, checksum, panel, channels, result)
            if _sha256(source) != checksum:
                raise ValueError("source changed while processing; results invalid")
            item["status"] = "complete"
            item["z"] = resolved_z
        except Exception as error:
            item.update(status="failed", error=f"{type(error).__name__}: {error}")
        item["elapsed_seconds"] = perf_counter() - start
        status["items"].append(item)
        write_json_atomic(destination / "status.json", status)
    completed = sum(item["status"] == "complete" for item in status["items"])
    status["status"] = (
        "complete" if completed == len(sources) else ("partial" if completed else "failed")
    )
    write_json_atomic(destination / "status.json", status)
    return destination
