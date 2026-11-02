from __future__ import annotations

import numpy as np
import pytest

from microscopy_benchmark.metrics import aggregate_metrics, evaluate_image


def test_evaluate_image_reports_counts_and_overlap_metrics() -> None:
    reference = np.array([[1, 1, 0], [0, 2, 2]], dtype=np.int32)
    prediction = np.array([[7, 7, 0], [0, 0, 8]], dtype=np.int32)

    result = evaluate_image(reference, prediction)

    assert result["reference_count"] == 2
    assert result["predicted_count"] == 2
    assert result["signed_count_error"] == 0
    assert result["absolute_count_error"] == 0
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 0)
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["binary_iou"] == pytest.approx(0.75)
    assert result["binary_dice"] == pytest.approx(6 / 7)
    assert result["mean_matched_iou"] == pytest.approx(0.75)


def test_evaluate_image_uses_declared_empty_mask_conventions() -> None:
    empty = np.zeros((2, 3), dtype=np.int32)

    both_empty = evaluate_image(empty, empty)
    one_sided = evaluate_image(np.array([[1, 0, 0]], dtype=np.int32), empty[:, :3][:1])

    assert (both_empty["precision"], both_empty["recall"], both_empty["f1"]) == (
        1.0,
        1.0,
        1.0,
    )
    assert both_empty["binary_iou"] == 1.0
    assert both_empty["binary_dice"] == 1.0
    assert both_empty["mean_matched_iou"] is None
    assert (one_sided["precision"], one_sided["recall"], one_sided["f1"]) == (
        0.0,
        0.0,
        0.0,
    )
    assert one_sided["binary_iou"] == 0.0
    assert one_sided["binary_dice"] == 0.0
    assert one_sided["mean_matched_iou"] is None


def test_aggregate_metrics_separates_macro_and_micro_results() -> None:
    rows = [
        {
            "reference_count": 2,
            "predicted_count": 2,
            "signed_count_error": 0,
            "absolute_count_error": 0,
            "tp": 1,
            "fp": 1,
            "fn": 1,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "binary_iou": 0.5,
            "binary_dice": 2 / 3,
            "mean_matched_iou": 0.75,
        },
        {
            "reference_count": 1,
            "predicted_count": 0,
            "signed_count_error": -1,
            "absolute_count_error": 1,
            "tp": 0,
            "fp": 0,
            "fn": 1,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "binary_iou": 0.0,
            "binary_dice": 0.0,
            "mean_matched_iou": None,
        },
    ]

    result = aggregate_metrics(rows)

    assert result["image_count"] == 2
    assert result["total_reference_objects"] == 3
    assert result["total_predicted_objects"] == 2
    assert result["count_mae"] == 0.5
    assert result["count_bias"] == -0.5
    assert result["macro_precision"] == 0.25
    assert result["macro_recall"] == 0.25
    assert result["macro_f1"] == 0.25
    assert result["macro_binary_iou"] == 0.25
    assert result["macro_binary_dice"] == pytest.approx(1 / 3)
    assert result["macro_mean_matched_iou"] == 0.75
    assert result["mean_matched_iou_image_count"] == 1
    assert (result["pooled_tp"], result["pooled_fp"], result["pooled_fn"]) == (1, 1, 2)
    assert result["micro_precision"] == 0.5
    assert result["micro_recall"] == pytest.approx(1 / 3)
    assert result["micro_f1"] == pytest.approx(0.4)
