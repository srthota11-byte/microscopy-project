import numpy as np
import pytest

from microscopy_benchmark.target_evaluation import score_target


def test_semantic_test_masks_never_produce_instance_scores():
    binary = np.array([[0, 255], [255, 0]], dtype="uint8")
    prediction = np.array([[0, 1], [2, 0]], dtype="int32")
    result = score_target(binary, prediction, "foreground")
    assert result["binary_dice"] == 1
    assert "f1" not in result and "reference_count" not in result


def test_instance_scores_keep_touching_nuclei_distinct():
    reference = np.array([[1, 1, 2, 2], [1, 1, 2, 2]], dtype="uint16")
    merged = np.ones((2, 4), dtype="int32")
    result = score_target(reference, merged, "instances")
    assert result["reference_count"] == 2
    assert result["f1"] < 1


def test_invalid_reference_type_and_shape_rejected():
    with pytest.raises(ValueError):
        score_target(np.ones((2, 2)), np.zeros((3, 3), "int32"), "foreground")
    with pytest.raises(ValueError):
        score_target(np.ones((2, 2)), np.zeros((2, 2), "int32"), "points")
