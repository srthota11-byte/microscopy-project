import numpy as np
import pytest

from microscopy_benchmark.point_metrics import evaluate_points


def test_point_matching_maximizes_valid_pairs_and_is_one_to_one():
    result = evaluate_points(np.array([[0., 0], [2., 0]]),
                             np.array([[1., 0], [-1., 0]]), radius=1.1)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 0)
    assert result["f1"] == 1


def test_far_predictions_and_duplicate_detections_are_not_true_positives():
    result = evaluate_points(np.array([[0., 0]]),
                             np.array([[0., 0], [0., 0], [30., 30]]), radius=2)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 0)
    assert result["signed_count_error"] == 2


def test_empty_points_and_invalid_inputs():
    empty = np.empty((0, 2))
    assert evaluate_points(empty, empty, radius=2)["f1"] == 1
    assert evaluate_points(np.array([[1., 1]]), empty, radius=2)["fn"] == 1
    with pytest.raises(ValueError):
        evaluate_points(np.array([[np.nan, 1]]), empty, radius=2)
    with pytest.raises(ValueError):
        evaluate_points(empty, empty, radius=-1)


def test_soma_detector_finds_two_bright_centers_without_mutating_image():
    from scipy.ndimage import gaussian_filter

    from microscopy_benchmark.soma_detection import detect_soma_points

    image = np.zeros((80, 80), dtype=float)
    image[20, 20] = image[60, 60] = 100
    image = gaussian_filter(image, 3)
    original = image.copy()
    points = detect_soma_points(image)
    assert evaluate_points(np.array([[20, 20], [60, 60]]), points, 3)["f1"] == 1
    np.testing.assert_array_equal(image, original)
    assert detect_soma_points(np.zeros((80, 80))).shape == (0, 2)
