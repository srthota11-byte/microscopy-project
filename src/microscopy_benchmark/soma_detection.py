"""Fixed difference-of-Gaussians starting point for Iba1 soma locations."""

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu


def detect_soma_points(image: np.ndarray) -> np.ndarray:
    source = np.asarray(image)
    if source.ndim != 2 or not source.size or not np.isfinite(source).all():
        raise ValueError("requires a finite nonempty 2D image")
    working = source.astype(float, copy=True)
    enhanced = np.maximum(gaussian_filter(working, 2) - gaussian_filter(working, 8), 0)
    positive = enhanced[enhanced > 0]
    if not positive.size:
        return np.empty((0, 2))
    threshold = float(threshold_otsu(positive))
    points_yx = peak_local_max(enhanced, min_distance=6, threshold_abs=threshold,
                               exclude_border=False)
    return points_yx[:, ::-1].astype(float)
