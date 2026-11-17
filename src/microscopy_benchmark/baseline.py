"""Classical threshold-and-watershed nuclei segmentation baseline."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_local, threshold_otsu
from skimage.morphology import remove_small_objects
from skimage.segmentation import relabel_sequential, watershed

from microscopy_benchmark.config import BaselineConfig


def segment_baseline(image: np.ndarray, config: BaselineConfig) -> np.ndarray:
    """Segment a 2D fluorescence image without modifying its source array."""
    source = np.asarray(image)
    if source.ndim != 2:
        raise ValueError(f"baseline segmentation requires a 2D image, got {source.ndim}D")
    if not np.issubdtype(source.dtype, np.number):
        raise TypeError(f"baseline segmentation requires numeric data, got {source.dtype}")
    if source.size == 0:
        return np.zeros(source.shape, dtype=np.int32)

    working = source.astype(np.float32, copy=True)
    if not np.isfinite(working).all():
        raise ValueError("baseline segmentation requires finite intensities")

    low, high = np.percentile(working, config.intensity_percentiles)
    if high <= low:
        return np.zeros(source.shape, dtype=np.int32)
    working -= low
    working /= high - low
    np.clip(working, 0.0, 1.0, out=working)

    if config.threshold_method == "global_otsu":
        foreground = working > threshold_otsu(working)
    else:
        local_threshold = threshold_local(
            working,
            block_size=config.local_block_size,
            offset=config.local_offset,
        )
        foreground = working > local_threshold

    foreground = remove_small_objects(foreground, max_size=config.min_object_size - 1)
    foreground = ndi.binary_fill_holes(foreground)
    if not foreground.any():
        return np.zeros(source.shape, dtype=np.int32)

    distance = ndi.distance_transform_edt(foreground)
    peak_coordinates = peak_local_max(
        distance,
        labels=foreground,
        min_distance=config.marker_min_distance,
        exclude_border=False,
    )
    components, component_count = ndi.label(foreground)
    if peak_coordinates.size:
        peak_pixels = tuple(peak_coordinates.T)
        peak_count = len(peak_coordinates)
        markers = np.zeros(source.shape, dtype=np.int32)
        markers[peak_pixels] = np.arange(1, peak_count + 1, dtype=np.int32)

        unseeded = np.ones(component_count + 1, dtype=bool)
        unseeded[0] = False
        unseeded[components[peak_pixels]] = False
        if unseeded.any():
            # Extend the connected-component fallback without changing the existing peaks.
            fallback = unseeded[components]
            markers[fallback] = peak_count + components[fallback]
    else:
        markers = components.astype(np.int32, copy=False)

    labels = watershed(-distance, markers=markers, mask=foreground)
    consecutive, _, _ = relabel_sequential(labels)
    return consecutive.astype(np.int32, copy=False)
