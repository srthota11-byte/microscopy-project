import numpy as np
import pytest

from microscopy_benchmark.iba1_experiment import (
    center_target,
    freeze_mouse_split,
    heatmap_points,
    select_development,
)


def test_mouse_split_is_stable_and_keeps_all_fields_together():
    rows = [{"id": f"BKO-{i}-S1-F{j}"} for i in (426, 428, 442, 443, 460, 462)
            for j in (1, 2)]
    a = freeze_mouse_split(rows)
    b = freeze_mouse_split(rows[::-1])
    assert {r["id"]: r["split"] for r in a} == {r["id"]: r["split"] for r in b}
    for mouse in {r["mouse"] for r in a}:
        assert len({r["split"] for r in a if r["mouse"] == mouse}) == 1
    assert {r["mouse"] for r in a if r["split"] == "evaluation"} == {"460", "443"}


def test_selection_uses_location_f1_first_and_forbids_evaluation_rows():
    rows = [{"sample": "one", "config": "a", "split": "development", "f1": .8,
             "absolute_count_error": 10},
            {"sample": "one", "config": "b", "split": "development", "f1": .6,
             "absolute_count_error": 0}]
    assert select_development(rows)["selected"] == "a"
    with pytest.raises(ValueError):
        select_development([dict(rows[0], split="evaluation")])


def test_center_targets_keep_unit_peaks_and_do_not_create_boundary_masks():
    target = center_target(np.array([[10.4, 12.2], [30., 30.]]), (40, 40))
    assert target[12, 10] == 1 and target[30, 30] == 1
    assert 0 < target[12, 11] < 1
    assert len(heatmap_points(target, .5)) == 2


def test_flat_zero_heatmap_has_no_detections():
    assert heatmap_points(np.zeros((40, 40)), .1).shape == (0, 2)


def test_valid_subpixel_edge_point_is_retained_but_outside_point_rejected():
    target = center_target(np.array([[39.8, 39.8]]), (40, 40))
    assert target[39, 39] == 1
    with pytest.raises(ValueError):
        center_target(np.array([[-.2, 2]]), (40, 40))


def test_selection_rejects_unequal_config_cohorts():
    rows = [{"sample": "one", "config": "a", "split": "development", "f1": 1.,
             "absolute_count_error": 0},
            {"sample": "two", "config": "b", "split": "development", "f1": .5,
             "absolute_count_error": 1}]
    with pytest.raises(ValueError):
        select_development(rows)
