"""Local comparison of experimental DAPI nuclei and Iba1 center predictions."""

import hashlib
import importlib.metadata
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries

from microscopy_benchmark.iba1_experiment import heatmap_points
from microscopy_benchmark.measurements import analyze_plane
from microscopy_benchmark.panels import AnalysisSettings, MarkerSettings, display_scale

MODEL_FILES = {
    "DAPI": "dapi-csrefiner-experimental.json",
    "Iba1": "iba1-point-experimental.json",
}
DISPLAY_PERCENTILES = (1, 99.8)


def run_trained_candidates(project, channels):
    python = project / ".venv-cellpose" / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )
    if not python.is_file():
        raise FileNotFoundError(f"The local model environment is missing: {python}")

    configs = {}
    for marker, filename in MODEL_FILES.items():
        image = channels[marker]
        if image.ndim != 2 or not image.size or not np.isfinite(image).all():
            raise ValueError(f"{marker} requires a finite native 2D image")
        config = json.loads((project / "configs" / filename).read_text(encoding="utf-8"))
        weights = project / config["weights_relative_to_repository"]
        if not weights.is_file():
            raise FileNotFoundError(f"The local {marker} checkpoint is missing: {weights}")
        with weights.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != config["weights_sha256"]:
            raise ValueError(f"The {marker} checkpoint does not match its recorded checksum")
        configs[marker] = config | {"weights_path": str(weights)}

    with tempfile.TemporaryDirectory(prefix="trained-microscopy-") as temporary:
        job = Path(temporary)
        for marker in configs:
            np.save(job / f"{marker}.npy", channels[marker], allow_pickle=False)
        (job / "models.json").write_text(json.dumps(configs), encoding="utf-8")
        try:
            result = subprocess.run(
                [str(python), str(project / "scripts/trained_candidate_worker.py"), str(job)],
                capture_output=True, text=True, errors="replace", timeout=600,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("The trained-model comparison exceeded 10 minutes") from error
        if result.returncode:
            detail = (result.stderr or result.stdout).strip().splitlines()
            message = detail[-1] if detail else f"exit code {result.returncode}"
            raise RuntimeError(f"Local model inference failed: {message}")
        labels = np.load(job / "dapi-labels.npy", allow_pickle=False)
        heatmap = np.load(job / "iba1-heatmap.npy", allow_pickle=False)
        environment = json.loads((job / "environment.json").read_text(encoding="utf-8"))

    if (
        labels.shape != channels["DAPI"].shape
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
    ):
        raise ValueError("The DAPI model returned an invalid instance image")
    if heatmap.shape != channels["Iba1"].shape:
        raise ValueError("The Iba1 model returned a misaligned score image")
    iba1_config = configs["Iba1"]
    iba1 = heatmap_points(
        heatmap, iba1_config["score_threshold"],
        min_distance=iba1_config["min_peak_separation_pixels"],
    )
    return {"DAPI": labels, "Iba1": iba1}, {"models": configs, "runtime": environment}


def _overlay(image, *, labels=None, points=None):
    gray = (display_scale(image, *DISPLAY_PERCENTILES) * 255).round().astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if labels is not None:
        rgb[find_boundaries(labels)] = (255, 80, 220)
    overlay = Image.fromarray(rgb)
    if points is not None:
        draw = ImageDraw.Draw(overlay)
        for x, y in points:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(0, 255, 180), width=2)
    buffer = io.BytesIO()
    overlay.save(buffer, format="PNG")
    return buffer.getvalue()


def build_trained_comparison(
    channels, panel, predictions, provenance, source, selection, info, revision
):
    """Compare against the original defaults and package the exact displayed overlays."""
    settings = AnalysisSettings(marker_settings={"Iba1": MarkerSettings()})
    baseline = analyze_plane(channels, panel, settings)["masks"]
    dapi_labels, iba1_points = predictions["DAPI"], predictions["Iba1"]
    counts = {
        "dapi_watershed_nuclei": int(baseline["DAPI"].max()),
        "dapi_trained_nuclei": int(np.count_nonzero(np.unique(dapi_labels))),
        "iba1_centers": len(iba1_points),
    }
    with source.open("rb") as handle:
        source_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    stat = source.stat()
    if (stat.st_size, stat.st_mtime_ns) != revision:
        raise ValueError("Source changed during comparison. Reopen the file and try again.")
    report = provenance | {
        "status": "experimental_unvalidated_on_lab_images",
        "scope": "one full native 2D plane",
        "source": str(source),
        "source_sha256": source_sha256,
        "source_size_bytes": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "selection_zero_based": selection,
        "pixel_size_um": info.pixel_size_um,
        "panel": panel.model_dump(mode="json"),
        "baseline_settings": settings.model_dump(mode="json"),
        "analysis_versions": {
            name: importlib.metadata.version(name) for name in ("numpy", "scikit-image", "scipy")
        },
        "display_percentiles": DISPLAY_PERCENTILES,
        "input_plane_sha256": {
            marker: hashlib.sha256(np.ascontiguousarray(image)).hexdigest()
            for marker, image in channels.items()
        },
        "counts": counts,
        "iba1_coordinate_convention": "zero-based x (column), y (row) on the native plane",
    }

    panels = {
        "DAPI": {
            "Native DAPI": _overlay(channels["DAPI"]),
            f"Original watershed · {counts['dapi_watershed_nuclei']} nuclei": _overlay(
                channels["DAPI"], labels=baseline["DAPI"]
            ),
            f"Trained DAPI · {counts['dapi_trained_nuclei']} nuclei": _overlay(
                channels["DAPI"], labels=dapi_labels
            ),
        },
        "Iba1": {
            "Native Iba1": _overlay(channels["Iba1"]),
            "Original Iba1 signal regions": _overlay(channels["Iba1"], labels=baseline["Iba1"]),
            f"Trained Iba1 · {counts['iba1_centers']} centers": _overlay(
                channels["Iba1"], points=iba1_points
            ),
        },
    }
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr("comparison.json", json.dumps(report, indent=2))
        for marker, views in panels.items():
            for kind, png in zip(("native", "baseline", "trained"), views.values(), strict=True):
                archive.writestr(f"{marker.lower()}-{kind}.png", png)
        for name, labels in (
            ("dapi-watershed-labels", baseline["DAPI"]),
            ("dapi-trained-labels", dapi_labels),
            ("iba1-original-signal-labels", baseline["Iba1"]),
        ):
            buffer = io.BytesIO()
            tifffile.imwrite(buffer, labels, photometric="minisblack")
            archive.writestr(f"{name}.tif", buffer.getvalue())
        table = io.StringIO()
        np.savetxt(table, iba1_points, fmt="%.0f", delimiter=",", header="x,y", comments="")
        archive.writestr("iba1-centers.csv", table.getvalue())
    return {"report": report, "panels": panels, "bundle": output.getvalue()}
