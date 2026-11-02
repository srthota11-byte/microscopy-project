"""Exploratory descriptors, algorithmic failure candidates and review figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.spatial.distance import cdist
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries


def compute_condition_descriptors(image, reference) -> dict[str, float]:
    values = np.asarray(image, dtype=float)
    regions = regionprops(reference)
    centroids = np.asarray([region.centroid for region in regions])
    crowding = 0.0
    if len(regions) > 1:
        distances = cdist(centroids, centroids)
        np.fill_diagonal(distances, np.inf)
        crowding = float(np.mean(1 / np.maximum(distances.min(axis=1), 1e-12)))
    return {
        "robust_contrast": float(np.percentile(values, 99) - np.percentile(values, 1)),
        "high_percentile_intensity": float(np.percentile(values, 99)),
        "background_estimate": (
            float(np.median(values[reference == 0])) if np.any(reference == 0) else None
        ),
        "reference_density": len(regions) / values.size,
        "median_reference_area": float(np.median([r.area for r in regions])) if regions else None,
        "centroid_crowding": crowding,
    }


def classify_failure_candidates(match_result, reference, prediction) -> list[dict]:
    flags = []
    for label in np.unique(prediction[prediction > 0]):
        overlaps = np.unique(reference[prediction == label])
        overlaps = overlaps[overlaps > 0]
        if len(overlaps) > 1:
            flags.append(
                {
                    "category": "merge",
                    "prediction_ids": [int(label)],
                    "reference_ids": overlaps.tolist(),
                    "status": "unverified",
                }
            )
    for label in np.unique(reference[reference > 0]):
        overlaps = np.unique(prediction[reference == label])
        overlaps = overlaps[overlaps > 0]
        if len(overlaps) > 1:
            flags.append(
                {
                    "category": "split",
                    "reference_ids": [int(label)],
                    "prediction_ids": overlaps.tolist(),
                    "status": "unverified",
                }
            )
    for category, ids, key in (
        ("miss", match_result.unmatched_reference, "reference_ids"),
        ("false_positive_debris", match_result.unmatched_prediction, "prediction_ids"),
    ):
        flags.extend(
            {"category": category, key: [int(label)], "status": "unverified"} for label in ids
        )
    return flags


def render_overlay(image, reference, prediction, *, title: str = ""):
    """Use display-only scaling with cyan reference and magenta prediction edges."""
    values = np.asarray(image, dtype=float).copy()
    low, high = np.percentile(values, (1, 99.8))
    display = np.clip((values - low) / (high - low), 0, 1) if high > low else values * 0
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.imshow(display, cmap="gray", vmin=0, vmax=1)
    for labels, color in ((reference, (0, 1, 1)), (prediction, (1, 0, 1))):
        rgba = np.zeros((*labels.shape, 4))
        rgba[find_boundaries(labels)] = (*color, 1)
        axis.imshow(rgba)
    axis.legend(
        handles=[
            Line2D([0], [0], color="cyan", label="Manual reference"),
            Line2D([0], [0], color="magenta", label="Prediction"),
        ]
    )
    axis.set_title(title)
    axis.set_axis_off()
    figure.tight_layout()
    return figure


def select_review_images(rows: pd.DataFrame) -> list[dict]:
    if rows["image_id"].duplicated().any():
        raise ValueError("review selection requires one row per image")
    selected = []
    used = set()
    for reason, column, ascending, count in (
        ("highest_f1", "f1", False, 2),
        ("lowest_f1", "f1", True, 2),
        ("lowest_contrast", "robust_contrast", True, 2),
        ("highest_crowding", "centroid_crowding", False, 2),
        ("unmatched_predictions", "unmatched_prediction_rate", False, 1),
        ("merge_split_candidates", "merge_split_count", False, 1),
        ("backfill", "f1", True, 10),
    ):
        remaining = rows[~rows["image_id"].isin(used)].sort_values(
            [column, "image_id"], ascending=[ascending, True], na_position="last"
        )
        for row in remaining.head(min(count, 10 - len(selected))).to_dict("records"):
            selected.append({**row, "selection_reason": reason, "qualitative_status": "unverified"})
            used.add(row["image_id"])
    return selected


def exploratory_condition_summary(rows: pd.DataFrame) -> dict:
    descriptors = [
        "robust_contrast",
        "high_percentile_intensity",
        "background_estimate",
        "reference_density",
        "median_reference_area",
        "centroid_crowding",
    ]
    result = {
        "status": "exploratory",
        "limitation": "Small groups and multiple comparisons; associations are not causal.",
        "descriptors": {},
    }
    for descriptor in descriptors:
        clean = rows[[descriptor, "f1"]].dropna()
        groups = []
        if not clean.empty and clean[descriptor].nunique() > 1:
            quartiles = pd.qcut(clean[descriptor], 4, duplicates="drop")
            for name, group in clean.groupby(quartiles, observed=True):
                groups.append(
                    {
                        "quartile": str(name),
                        "image_count": len(group),
                        "mean_f1": float(group["f1"].mean()),
                    }
                )
        correlation = (
            clean[descriptor].corr(clean["f1"], method="spearman")
            if (len(clean) > 1 and clean[descriptor].nunique() > 1 and clean["f1"].nunique() > 1)
            else np.nan
        )
        result["descriptors"][descriptor] = {
            "image_count": len(clean),
            "quartiles": groups,
            "spearman_f1": float(correlation) if np.isfinite(correlation) else None,
        }
    return result
