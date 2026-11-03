"""Candidate marker-specific detectors and explicit reference-mask evaluation."""

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import apply_hysteresis_threshold, threshold_otsu
from skimage.segmentation import relabel_sequential, watershed

from microscopy_benchmark.metrics import evaluate_image


def detect_signal(image, roi, options):
    source = np.asarray(image)
    if source.ndim != 2 or source.shape != roi.shape or not roi.any():
        raise ValueError("detector requires matching nonempty 2D image/ROI")
    if not np.isfinite(source).all():
        raise ValueError("detector requires finite intensities")
    processed = source.astype(np.float64, copy=True)
    enhanced = options.detection_method != "threshold"
    if enhanced:
        if options.smoothing_sigma:
            processed = ndi.gaussian_filter(processed, options.smoothing_sigma)
        if options.background_sigma:
            processed = np.maximum(
                processed - ndi.gaussian_filter(processed, options.background_sigma), 0
            )
    threshold_values = processed[roi]
    if options.threshold_method == "robust_otsu":
        threshold_values = np.minimum(threshold_values, np.percentile(threshold_values, 99.5))
    threshold = (
        float(options.manual_threshold)
        if options.threshold_method == "manual"
        else float(threshold_otsu(threshold_values))
    )
    if options.detection_method == "process_hysteresis":
        masked = np.where(roi, processed, -np.inf)
        foreground = apply_hysteresis_threshold(
            masked, threshold * options.low_threshold_ratio, threshold
        )
    else:
        foreground = (processed > threshold) & roi
    labels, _ = ndi.label(foreground)
    if options.detection_method == "puncta_watershed" and foreground.any():
        coordinates = peak_local_max(
            processed, labels=labels, min_distance=options.marker_distance, exclude_border=False
        )
        markers = np.zeros(source.shape, dtype=np.int32)
        if coordinates.size:
            markers[tuple(coordinates.T)] = np.arange(1, len(coordinates) + 1)
            # A component with no peak must not silently disappear.
            for component in range(1, int(labels.max()) + 1):
                mask = labels == component
                if not np.any(markers[mask]):
                    index = np.argmax(np.where(mask, processed, -np.inf))
                    markers.flat[index] = int(markers.max()) + 1
            labels = watershed(-processed, markers, mask=foreground)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= options.min_area
    keep[0] = False
    labels = np.where(keep[labels], labels, 0)
    labels, _, _ = relabel_sequential(labels)
    return labels.astype(np.int32), {
        "algorithm": options.detection_method,
        "threshold_method": options.threshold_method,
        "histogram_clip_percentile": 99.5 if options.threshold_method == "robust_otsu" else None,
        "threshold": threshold,
        "threshold_space": "processed_intensity" if enhanced else "native_intensity",
        "low_threshold": threshold * options.low_threshold_ratio
        if options.detection_method == "process_hysteresis"
        else None,
        "smoothing_sigma_pixels": options.smoothing_sigma if enhanced else 0,
        "background_sigma_pixels": options.background_sigma if enhanced else 0,
    }


def validate_reference(reference, prediction, *, kind, roi=None):
    reference, prediction = np.asarray(reference), np.asarray(prediction)
    if reference.ndim != 2 or reference.shape != prediction.shape or not reference.size:
        raise ValueError("reference must match the full selected plane shape")
    if not np.issubdtype(prediction.dtype, np.integer) or np.any(prediction < 0):
        raise ValueError("prediction requires nonnegative integer labels")
    evaluated_pixels = reference.size
    if roi is not None:
        roi = np.asarray(roi, dtype=bool)
        if roi.shape != reference.shape or not roi.any():
            raise ValueError("evaluation ROI must match the plane and include pixels")
        evaluated_pixels = int(roi.sum())
        reference = np.where(roi, reference, 0)
        prediction = np.where(roi, prediction, 0)
    if kind == "instances":
        if not np.issubdtype(reference.dtype, np.integer) or np.any(reference < 0):
            raise ValueError(
                "instance reference requires nonnegative integer labels, not RGB or probabilities"
            )
        return {
            "reference_kind": kind,
            "evaluated_pixels": evaluated_pixels,
            **evaluate_image(reference, prediction),
        }
    if kind != "foreground":
        raise ValueError("choose instances or foreground")
    if not np.isin(reference, [0, 1, 255]).all():
        raise ValueError("foreground reference must be a binary mask (0/1 or 0/255)")
    truth, detected = reference > 0, prediction > 0
    intersection = np.count_nonzero(truth & detected)
    denominator = np.count_nonzero(truth) + np.count_nonzero(detected)
    union = np.count_nonzero(truth | detected)
    return {
        "reference_kind": kind,
        "evaluated_pixels": evaluated_pixels,
        "binary_dice": float(2 * intersection / denominator) if denominator else 1.0,
        "binary_iou": float(intersection / union) if union else 1.0,
    }
