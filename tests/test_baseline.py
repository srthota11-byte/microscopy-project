from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.draw import disk
from skimage.feature import peak_local_max

from microscopy_benchmark.baseline import segment_baseline
from microscopy_benchmark.config import BaselineConfig


def _config(**overrides: object) -> BaselineConfig:
    values: dict[str, object] = {
        "threshold_method": "global_otsu",
        "min_object_size": 16,
        "marker_min_distance": 3,
    }
    values.update(overrides)
    return BaselineConfig.model_validate(values)


def _two_touching_nuclei() -> np.ndarray:
    image = np.zeros((64, 64), dtype=np.uint16)
    for center in ((32, 25), (32, 39)):
        rows, columns = disk(center, 10, shape=image.shape)
        image[rows, columns] = np.iinfo(image.dtype).max
    return image


def test_segmentation_does_not_mutate_or_coerce_input() -> None:
    image = _two_touching_nuclei()
    original = image.copy()
    original_dtype = image.dtype

    labels = segment_baseline(image, _config())

    np.testing.assert_array_equal(image, original)
    assert image.dtype == original_dtype
    assert labels.dtype == np.int32


def test_segmentation_is_deterministic_with_consecutive_labels() -> None:
    image = _two_touching_nuclei()

    first = segment_baseline(image, _config())
    second = segment_baseline(image, _config())

    np.testing.assert_array_equal(first, second)
    assert set(np.unique(first)) == set(range(int(first.max()) + 1))
    assert first[0, 0] == 0


def test_empty_image_returns_background_only() -> None:
    labels = segment_baseline(np.zeros((32, 32), dtype=np.uint16), _config())

    assert labels.shape == (32, 32)
    assert labels.dtype == np.int32
    assert not labels.any()


def test_small_objects_are_removed() -> None:
    image = np.zeros((64, 64), dtype=np.uint16)
    image[5:7, 5:7] = 60_000
    image[30:40, 30:40] = 60_000

    labels = segment_baseline(image, _config(min_object_size=16))

    assert labels[5:7, 5:7].max() == 0
    assert labels[30:40, 30:40].min() > 0
    assert labels.max() == 1


def test_foreground_removed_by_area_filter_returns_background_only() -> None:
    image = np.zeros((16, 16), dtype=np.uint16)
    image[5, 5] = 60_000
    labels = segment_baseline(image, _config(min_object_size=2, intensity_percentiles=(0, 100)))
    np.testing.assert_array_equal(labels, np.zeros(image.shape, dtype=np.int32))


def test_watershed_separates_touching_nuclei() -> None:
    labels = segment_baseline(
        _two_touching_nuclei(),
        _config(marker_min_distance=5),
    )

    assert labels.max() == 2
    assert labels[32, 25] != labels[32, 39]


def test_disconnected_components_with_peaks_keep_their_own_labels() -> None:
    image = np.zeros((64, 64), dtype=np.uint16)
    rows, columns = disk((20, 20), 6, shape=image.shape)
    image[rows, columns] = 60_000
    image[44, 44] = 60_000
    labels = segment_baseline(image, _config(min_object_size=1, marker_min_distance=10))

    np.testing.assert_array_equal(labels > 0, image > 0)
    assert np.all(labels[rows, columns] == 1)
    assert labels[44, 44] == 2


@pytest.mark.parametrize("width", [1, 2])
def test_watershed_keeps_unseeded_component_at_minimum_size(width: int) -> None:
    image = np.zeros((64, 64), dtype=np.uint16)
    rows, columns = disk((20, 20), 6, shape=image.shape)
    image[rows, columns] = 60_000
    small_component = np.s_[20 : 20 + width, 28 : 28 + width]
    image[small_component] = 60_000
    config = _config(min_object_size=width**2, marker_min_distance=10)

    # The nearby disk peak suppresses the small component's peaks across the background gap.
    foreground = image > 0
    assert ndi.label(foreground)[1] == 2
    peaks = peak_local_max(
        ndi.distance_transform_edt(foreground),
        labels=foreground,
        min_distance=config.marker_min_distance,
        exclude_border=False,
    )
    np.testing.assert_array_equal(peaks, [[20, 20]])

    labels = segment_baseline(image, config)
    np.testing.assert_array_equal(labels > 0, foreground)
    assert labels.dtype == np.int32
    assert np.all(labels[rows, columns] == 1)
    assert np.all(labels[small_component] == 2)

