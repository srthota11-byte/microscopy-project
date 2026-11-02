import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from microscopy_benchmark.matching import match_instances
from microscopy_benchmark.visualization import (
    classify_failure_candidates,
    compute_condition_descriptors,
    render_overlay,
    select_review_images,
)


def test_descriptors_have_hand_checkable_values():
    image = np.arange(100).reshape(10, 10).astype(np.uint16)
    reference = np.zeros((10, 10), dtype=np.int32)
    reference[1:3, 1:3] = 1
    reference[5:7, 5:7] = 2
    result = compute_condition_descriptors(image, reference)
    assert result["robust_contrast"] == np.percentile(image, 99) - np.percentile(image, 1)
    assert result["high_percentile_intensity"] == np.percentile(image, 99)
    assert result["background_estimate"] == np.median(image[reference == 0])
    assert result["reference_density"] == 0.02
    assert result["median_reference_area"] == 4
    assert result["centroid_crowding"] == 1 / np.sqrt(32)


def test_merge_split_miss_and_false_positive_flags_remain_unverified():
    reference = np.array([[1, 1, 2, 2, 0], [3, 3, 0, 0, 0]])
    prediction = np.array([[1, 1, 1, 1, 0], [2, 3, 0, 0, 4]])
    flags = classify_failure_candidates(
        match_instances(reference, prediction), reference, prediction
    )
    assert {flag["category"] for flag in flags} == {
        "merge",
        "split",
        "miss",
        "false_positive_debris",
    }
    assert all(flag["status"] == "unverified" for flag in flags)


def test_review_selection_is_stable_and_unique():
    rows = pd.DataFrame(
        [
            {
                "image_id": f"image-{i:02}",
                "f1": i / 12,
                "robust_contrast": i,
                "centroid_crowding": i,
                "unmatched_prediction_rate": 0.2,
                "merge_split_count": 1,
            }
            for i in range(12)
        ]
    )
    selected = select_review_images(rows)
    assert selected == select_review_images(rows.iloc[::-1])
    assert len(selected) == len({row["image_id"] for row in selected}) == 10
    assert [row["image_id"] for row in selected[:4]] == [
        "image-11",
        "image-10",
        "image-00",
        "image-01",
    ]


def test_overlay_preserves_input_and_has_distinct_legends():
    image = np.arange(100, dtype=np.uint16).reshape(10, 10)
    original = image.copy()
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[2:5, 2:5] = 1
    figure = render_overlay(image, labels, labels)
    np.testing.assert_array_equal(image, original)
    assert {text.get_text() for text in figure.axes[0].get_legend().get_texts()} == {
        "Manual reference",
        "Prediction",
    }
    plt.close(figure)
