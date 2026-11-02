"""One-to-one instance matching by intersection over union."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class MatchResult:
    pairs: tuple[tuple[int, int], ...]
    pair_ious: tuple[float, ...]
    tp: int
    fp: int
    fn: int
    unmatched_reference: tuple[int, ...]
    unmatched_prediction: tuple[int, ...]


def match_instances(
    reference: np.ndarray, prediction: np.ndarray, *, iou_threshold: float = 0.50
) -> MatchResult:
    """Match positive instance labels by maximum-total-IoU assignment."""
    _validate_label_images(reference, prediction)
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")

    reference_ids = np.unique(reference[reference > 0])
    prediction_ids = np.unique(prediction[prediction > 0])
    if len(reference_ids) == 0 or len(prediction_ids) == 0:
        return MatchResult(
            pairs=(),
            pair_ious=(),
            tp=0,
            fp=int(len(prediction_ids)),
            fn=int(len(reference_ids)),
            unmatched_reference=tuple(int(value) for value in reference_ids),
            unmatched_prediction=tuple(int(value) for value in prediction_ids),
        )

    reference_areas = _label_areas(reference, reference_ids)
    prediction_areas = _label_areas(prediction, prediction_ids)
    intersections = np.zeros((len(reference_ids), len(prediction_ids)), dtype=np.int64)
    overlap = (reference > 0) & (prediction > 0)
    if np.any(overlap):
        pair_indices = np.column_stack(
            (
                np.searchsorted(reference_ids, reference[overlap]),
                np.searchsorted(prediction_ids, prediction[overlap]),
            )
        )
        unique_pairs, counts = np.unique(pair_indices, axis=0, return_counts=True)
        intersections[unique_pairs[:, 0], unique_pairs[:, 1]] = counts

    unions = (
        reference_areas[:, np.newaxis]
        + prediction_areas[np.newaxis, :]
        - intersections
    )
    ious = np.divide(
        intersections,
        unions,
        out=np.zeros(intersections.shape, dtype=np.float64),
        where=unions > 0,
    )
    reference_indices, prediction_indices = linear_sum_assignment(-ious)
    accepted = [
        (int(ref_index), int(pred_index), float(ious[ref_index, pred_index]))
        for ref_index, pred_index in zip(reference_indices, prediction_indices, strict=True)
        if ious[ref_index, pred_index] >= iou_threshold
    ]
    accepted.sort(key=lambda item: int(reference_ids[item[0]]))

    pairs = tuple(
        (int(reference_ids[ref_index]), int(prediction_ids[pred_index]))
        for ref_index, pred_index, _ in accepted
    )
    pair_ious = tuple(iou for _, _, iou in accepted)
    matched_reference = {pair[0] for pair in pairs}
    matched_prediction = {pair[1] for pair in pairs}
    unmatched_reference = tuple(
        int(value) for value in reference_ids if int(value) not in matched_reference
    )
    unmatched_prediction = tuple(
        int(value) for value in prediction_ids if int(value) not in matched_prediction
    )
    return MatchResult(
        pairs=pairs,
        pair_ious=pair_ious,
        tp=len(pairs),
        fp=len(unmatched_prediction),
        fn=len(unmatched_reference),
        unmatched_reference=unmatched_reference,
        unmatched_prediction=unmatched_prediction,
    )


def _label_areas(labels: np.ndarray, ids: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(ids, labels[labels > 0])
    return np.bincount(indices, minlength=len(ids)).astype(np.int64, copy=False)


def _validate_label_images(reference: np.ndarray, prediction: np.ndarray) -> None:
    if reference.ndim != 2 or prediction.ndim != 2:
        raise ValueError("reference and prediction must both be 2D label images")
    if reference.shape != prediction.shape:
        raise ValueError(
            f"reference shape {reference.shape} does not match prediction shape {prediction.shape}"
        )
    if not np.issubdtype(reference.dtype, np.integer) or not np.issubdtype(
        prediction.dtype, np.integer
    ):
        raise TypeError("reference and prediction labels must use integer dtypes")
    if np.any(reference < 0) or np.any(prediction < 0):
        raise ValueError("reference and prediction labels must be nonnegative")
