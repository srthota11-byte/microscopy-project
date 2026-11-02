from __future__ import annotations

import numpy as np

from microscopy_benchmark.matching import match_instances


def test_match_instances_finds_exact_matches_with_sparse_ids() -> None:
    reference = np.array([[10, 10, 0], [0, 1000, 1000]], dtype=np.int32)
    prediction = np.array([[7, 7, 0], [0, 42, 42]], dtype=np.int32)

    result = match_instances(reference, prediction)

    assert result.pairs == ((10, 7), (1000, 42))
    assert result.pair_ious == (1.0, 1.0)
    assert (result.tp, result.fp, result.fn) == (2, 0, 0)
    assert result.unmatched_reference == ()
    assert result.unmatched_prediction == ()


def test_match_instances_accepts_iou_exactly_at_threshold() -> None:
    reference = np.array([[1, 1]], dtype=np.int32)
    prediction = np.array([[0, 9]], dtype=np.int32)

    result = match_instances(reference, prediction, iou_threshold=0.50)

    assert result.pairs == ((1, 9),)
    assert result.pair_ious == (0.5,)
    assert (result.tp, result.fp, result.fn) == (1, 0, 0)


def test_match_instances_maximizes_total_iou_instead_of_greedy_choice() -> None:
    reference = np.array([1] * 9 + [1] * 8 + [2] * 8, dtype=np.int32).reshape(5, 5)
    prediction = np.array([1] * 9 + [2] * 8 + [1] * 8, dtype=np.int32).reshape(5, 5)

    result = match_instances(reference, prediction, iou_threshold=0.10)

    assert set(result.pairs) == {(1, 2), (2, 1)}
    assert (result.tp, result.fp, result.fn) == (2, 0, 0)


def test_match_instances_merge_remains_one_to_one() -> None:
    reference = np.array([[1, 1, 2, 2]], dtype=np.int32)
    prediction = np.array([[5, 5, 5, 5]], dtype=np.int32)

    result = match_instances(reference, prediction)

    assert (result.tp, result.fp, result.fn) == (1, 0, 1)
    assert len(result.pairs) == 1
    assert result.pair_ious == (0.5,)


def test_match_instances_split_remains_one_to_one() -> None:
    reference = np.array([[3, 3, 3, 3]], dtype=np.int32)
    prediction = np.array([[8, 8, 9, 9]], dtype=np.int32)

    result = match_instances(reference, prediction)

    assert (result.tp, result.fp, result.fn) == (1, 1, 0)
    assert len(result.pairs) == 1


def test_match_instances_reports_one_sided_empty_masks() -> None:
    reference = np.array([[0, 4]], dtype=np.int32)
    prediction = np.zeros_like(reference)

    result = match_instances(reference, prediction)

    assert result.pairs == ()
    assert (result.tp, result.fp, result.fn) == (0, 0, 1)
    assert result.unmatched_reference == (4,)
    assert result.unmatched_prediction == ()
