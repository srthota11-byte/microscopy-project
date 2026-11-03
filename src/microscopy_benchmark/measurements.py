"""Native-plane exploratory fluorescence measurements with explicit denominators."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops

from microscopy_benchmark.baseline import segment_baseline
from microscopy_benchmark.config import StarDistConfig
from microscopy_benchmark.detection import detect_signal
from microscopy_benchmark.panels import AnalysisSettings, MarkerSettings, PanelConfig
from microscopy_benchmark.pretrained import segment_stardist


def _rectangle(shape, roi):
    mask = np.ones(shape, dtype=bool) if roi is None else np.zeros(shape, dtype=bool)
    if roi is not None:
        if roi.x1 > shape[1] or roi.y1 > shape[0]:
            raise ValueError("ROI is outside the native plane")
        mask[roi.y0 : roi.y1, roi.x0 : roi.x1] = True
    return mask


def _intensity(values, background):
    return {
        "raw_mean": float(values.mean()),
        "raw_integrated": float(values.sum()),
        "corrected_mean": float(values.mean() - background),
        "corrected_integrated": float(values.sum() - background * values.size),
    }


def analyze_plane(
    channels: Mapping[str, np.ndarray],
    panel: PanelConfig,
    settings: AnalysisSettings,
    *,
    pixel_size_um=None,
    significant_bits=None,
    model=None,
) -> dict:
    assigned = [marker for marker in panel.markers if marker.channel is not None]
    if not assigned:
        raise ValueError("panel requires at least one assigned marker")
    if set(settings.marker_settings) - {m.name for m in assigned}:
        raise ValueError("settings reference unknown or unassigned marker")
    shape = None
    for marker in assigned:
        if marker.name not in channels:
            raise ValueError(f"missing selected plane for {marker.name}")
        array = np.asarray(channels[marker.name])
        if array.ndim != 2 or not array.size or not np.isfinite(array).all():
            raise ValueError("analysis requires nonempty finite native 2D planes")
        if shape is not None and array.shape != shape:
            raise ValueError("all marker planes must have the same shape")
        shape = array.shape
    if pixel_size_um is not None and (
        len(pixel_size_um) != 2 or not all(np.isfinite(v) and v > 0 for v in pixel_size_um)
    ):
        raise ValueError("XY spacing must contain two positive finite values")
    area_scale = float(np.prod(pixel_size_um)) if pixel_size_um is not None else None
    roi = _rectangle(shape, settings.roi)
    roi_edge = roi & ~ndi.binary_erosion(roi)
    masks, objects, summaries = {}, [], []
    backgrounds = {}
    for marker in assigned:
        array = np.asarray(channels[marker.name])
        options = settings.marker_settings.get(marker.name, MarkerSettings())
        background = float(options.background)
        if options.background_roi is not None:
            background = float(np.median(array[_rectangle(shape, options.background_roi)]))
        backgrounds[marker.name] = background
        values = array[roi].astype(np.float64)
        if "nuclei" in marker.roles:
            if settings.nuclei_method == "stardist":
                if model is None:
                    raise ValueError("explicitly load a StarDist model before analysis")
                star = StarDistConfig(
                    percentile_low=1,
                    percentile_high=99.8,
                    probability_threshold=float(model.thresholds.prob),
                    nms_threshold=float(model.thresholds.nms),
                )
                labels = segment_stardist(array, star, model)
            else:
                working = array
                if settings.nuclei_method == "smoothed_baseline":
                    working = ndi.gaussian_filter(array.astype(float), 0.8)
                    working = np.maximum(working - ndi.gaussian_filter(working, 12), 0)
                labels = segment_baseline(working, settings.nuclei)
            labels = labels.copy()
            labels[~roi] = 0
            ids = np.unique(labels[labels > 0])
            remapped = np.zeros(shape, dtype=np.int32)
            for index, label in enumerate(ids, 1):
                remapped[labels == label] = index
            labels = remapped
            threshold = None
            algorithm = f"nuclei_{settings.nuclei_method}"
        else:
            labels, detection_evidence = detect_signal(array, roi, options)
            threshold = detection_evidence["threshold"]
            algorithm = detection_evidence["algorithm"]
        masks[marker.name] = labels
        foreground = labels > 0
        for region in regionprops(labels):
            selected = labels == region.label
            row = {
                "marker": marker.name,
                "label_id": int(region.label),
                "object_type": "nucleus" if "nuclei" in marker.roles else "signal_region",
                "area_pixels": int(region.area),
                "area_um2": float(region.area * area_scale) if area_scale else None,
                "centroid_y": float(region.centroid[0]),
                "centroid_x": float(region.centroid[1]),
                "touches_roi_border": bool(np.any(selected & roi_edge)),
                **_intensity(array[selected].astype(np.float64), background),
            }
            objects.append(row)
        saturation = None
        if significant_bits is not None:
            if not isinstance(significant_bits, int) or not 1 <= significant_bits <= 64:
                raise ValueError("significant bit depth must be between 1 and 64")
            saturation = float(np.mean(values >= (2**significant_bits - 1)))
        summaries.append(
            {
                "marker": marker.name,
                "roles": list(marker.roles),
                "object_count": int(labels.max()),
                "roi_pixels": int(roi.sum()),
                "positive_pixels": int(foreground.sum()),
                "positive_fraction": float(foreground.sum() / roi.sum()),
                "positive_area_um2": float(foreground.sum() * area_scale) if area_scale else None,
                "native_min": float(values.min()),
                "native_max": float(values.max()),
                "background": background,
                "background_estimator": (
                    "roi_median" if options.background_roi is not None else "scalar"
                ),
                "saturation_fraction": saturation,
                "empty_mask": not bool(foreground.any()),
                "algorithm": algorithm,
                "threshold_native": threshold
                if "nuclei" not in marker.roles and options.detection_method == "threshold"
                else None,
                "detection_evidence": detection_evidence
                if "nuclei" not in marker.roles
                else {"algorithm": algorithm},
                "connectivity": 1,
                **_intensity(values, background),
            }
        )
    associations = []
    if settings.compartment_marker is not None:
        if settings.compartment_marker not in masks:
            raise ValueError("compartment marker is not assigned")
        compartment = masks[settings.compartment_marker] > 0
        for marker in assigned:
            if marker.name == settings.compartment_marker:
                continue
            target = masks[marker.name] > 0
            intersection = int(np.count_nonzero(target & compartment))
            centroids = [region.centroid for region in regionprops(masks[marker.name])]
            associations.append(
                {
                    "compartment_marker": settings.compartment_marker,
                    "target_marker": marker.name,
                    "interpretation": "selected-plane spatial association",
                    "intersection_pixels": intersection,
                    "fraction_of_compartment": intersection / int(compartment.sum())
                    if compartment.any()
                    else None,
                    "fraction_of_target": intersection / int(target.sum())
                    if target.any()
                    else None,
                    "puncta_centroids_inside": sum(
                        bool(compartment[int(y), int(x)]) for y, x in centroids
                    )
                    if "puncta" in marker.roles
                    else None,
                    "target_mean_in_compartment": float(channels[marker.name][compartment].mean())
                    if compartment.any()
                    else None,
                    "target_corrected_mean_in_compartment": (
                        float(channels[marker.name][compartment].mean()) - backgrounds[marker.name]
                    )
                    if compartment.any()
                    else None,
                }
            )
    return {
        "masks": masks,
        "objects": objects,
        "summaries": summaries,
        "associations": associations,
        "validation_status": "experimental_unvalidated",
        "mapping_confirmed": panel.mapping_confirmed,
        "pixel_size_um": pixel_size_um,
        "analysis_dimension": "native_2d_plane",
    }
