"""Count, instance, and foreground segmentation metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from microscopy_benchmark.matching import match_instances


def evaluate_image(
    reference: np.ndarray, prediction: np.ndarray
) -> dict[str, float | int | None]:
    """Compute all declared metrics for one pair of label images."""
    match = match_instances(reference, prediction)
    reference_count = int(np.unique(reference[reference > 0]).size)
    predicted_count = int(np.unique(prediction[prediction > 0]).size)
    signed_error = predicted_count - reference_count

    if reference_count == 0 and predicted_count == 0:
        precision = recall = f1 = 1.0
    elif reference_count == 0 or predicted_count == 0:
        precision = recall = f1 = 0.0
    else:
        precision = match.tp / (match.tp + match.fp)
        recall = match.tp / (match.tp + match.fn)
        f1 = 2 * match.tp / (2 * match.tp + match.fp + match.fn)

    reference_foreground = reference > 0
    prediction_foreground = prediction > 0
    intersection = int(np.count_nonzero(reference_foreground & prediction_foreground))
    reference_area = int(np.count_nonzero(reference_foreground))
    prediction_area = int(np.count_nonzero(prediction_foreground))
    union = reference_area + prediction_area - intersection
    binary_iou = 1.0 if union == 0 else intersection / union
    foreground_sum = reference_area + prediction_area
    binary_dice = 1.0 if foreground_sum == 0 else 2 * intersection / foreground_sum

    return {
        "reference_count": reference_count,
        "predicted_count": predicted_count,
        "signed_count_error": signed_error,
        "absolute_count_error": abs(signed_error),
        "tp": match.tp,
        "fp": match.fp,
        "fn": match.fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "binary_iou": binary_iou,
        "binary_dice": binary_dice,
        "mean_matched_iou": (
            float(np.mean(match.pair_ious)) if match.pair_ious else None
        ),
    }


def aggregate_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Aggregate image-level rows without conflating macro and micro metrics."""
    if not rows:
        raise ValueError("at least one image-level metric row is required")

    pooled_tp = sum(int(row["tp"]) for row in rows)
    pooled_fp = sum(int(row["fp"]) for row in rows)
    pooled_fn = sum(int(row["fn"]) for row in rows)
    matched_ious = [
        float(row["mean_matched_iou"])
        for row in rows
        if row["mean_matched_iou"] is not None
    ]

    return {
        "image_count": len(rows),
        "total_reference_objects": sum(int(row["reference_count"]) for row in rows),
        "total_predicted_objects": sum(int(row["predicted_count"]) for row in rows),
        "count_mae": _mean(rows, "absolute_count_error"),
        "count_bias": _mean(rows, "signed_count_error"),
        "macro_precision": _mean(rows, "precision"),
        "macro_recall": _mean(rows, "recall"),
        "macro_f1": _mean(rows, "f1"),
        "macro_binary_iou": _mean(rows, "binary_iou"),
        "macro_binary_dice": _mean(rows, "binary_dice"),
        "macro_mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else None,
        "mean_matched_iou_image_count": len(matched_ious),
        "pooled_tp": pooled_tp,
        "pooled_fp": pooled_fp,
        "pooled_fn": pooled_fn,
        "micro_precision": _safe_ratio(pooled_tp, pooled_tp + pooled_fp),
        "micro_recall": _safe_ratio(pooled_tp, pooled_tp + pooled_fn),
        "micro_f1": _safe_ratio(2 * pooled_tp, 2 * pooled_tp + pooled_fp + pooled_fn),
    }


def _mean(rows: Sequence[Mapping[str, object]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def _safe_ratio(numerator: int, denominator: int) -> float:
    return 1.0 if denominator == 0 else numerator / denominator
