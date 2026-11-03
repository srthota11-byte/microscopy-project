import numpy as np
import pytest

from microscopy_benchmark.detection import detect_signal, validate_reference
from microscopy_benchmark.panels import MarkerSettings


def test_process_hysteresis_retains_connected_dim_process_not_isolated_dim_noise():
    image = np.zeros((40, 40), dtype=np.uint16)
    image[18:23, 18:23] = 100
    image[20, 23:34] = 35
    image[5, 5:10] = 35
    before = image.copy()
    labels, evidence = detect_signal(
        image,
        np.ones(image.shape, bool),
        MarkerSettings(
            detection_method="process_hysteresis",
            threshold_method="manual",
            manual_threshold=60,
            low_threshold_ratio=0.4,
            smoothing_sigma=0,
            background_sigma=0,
            min_area=1,
        ),
    )
    assert labels[20, 30] > 0
    assert labels[5, 7] == 0
    np.testing.assert_array_equal(image, before)
    assert evidence["threshold_space"] == "processed_intensity"


def test_spot_detection_separates_two_synthetic_peaks():
    yy, xx = np.mgrid[:48, :48]
    image = 20 + 200 * np.exp(-((xx - 19) ** 2 + (yy - 24) ** 2) / 8)
    image += 180 * np.exp(-((xx - 28) ** 2 + (yy - 24) ** 2) / 8)
    labels, _ = detect_signal(
        image,
        np.ones(image.shape, bool),
        MarkerSettings(
            detection_method="puncta_watershed",
            threshold_method="manual",
            manual_threshold=20,
            smoothing_sigma=0.5,
            background_sigma=8,
            marker_distance=4,
            min_area=3,
        ),
    )
    assert labels.max() == 2
    assert labels[24, 19] != labels[24, 28]


def test_reference_validation_requires_real_labels_and_computes_metrics():
    reference = np.array([[0, 1, 1], [0, 0, 0]], dtype=np.int32)
    prediction = reference.copy()
    result = validate_reference(reference, prediction, kind="instances")
    assert result["f1"] == 1
    assert result["binary_dice"] == 1
    with pytest.raises(ValueError):
        validate_reference(reference.astype(float), prediction, kind="instances")
    with pytest.raises(ValueError):
        validate_reference(reference, np.ones((3, 3), dtype=np.int32), kind="instances")
    semantic = validate_reference(reference > 0, prediction, kind="foreground")
    assert semantic["binary_dice"] == 1
    assert "f1" not in semantic


def test_robust_threshold_does_not_let_one_bright_artifact_hide_ordinary_signal():
    image = np.full((64, 64), 10, dtype=np.uint16)
    image[10:20, 10:20] = 100
    image[40, 40] = 60000
    labels, evidence = detect_signal(
        image,
        np.ones(image.shape, bool),
        MarkerSettings(threshold_method="robust_otsu", min_area=4),
    )
    assert labels[15, 15] > 0
    assert labels[0, 0] == 0
    assert evidence["threshold"] < 100


def test_reference_evaluation_uses_the_same_roi_for_truth_and_prediction():
    reference = np.array([[1, 1, 0, 2, 2]], dtype=np.int32)
    prediction = np.array([[1, 1, 0, 0, 0]], dtype=np.int32)
    result = validate_reference(
        reference, prediction, kind="instances", roi=np.array([[True, True, True, False, False]])
    )
    assert result["f1"] == 1
    assert result["evaluated_pixels"] == 3
