"""One-to-one distance matching for human point annotations, never mask scoring."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def evaluate_points(reference: np.ndarray, prediction: np.ndarray, radius: float) -> dict:
    arrays = [np.asarray(a, dtype=float) for a in (reference, prediction)]
    if (not np.isfinite(radius) or radius <= 0 or any(
            a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all() for a in arrays)):
        raise ValueError("requires finite Nx2 point arrays and a positive matching radius")
    ref, pred = arrays
    tp, distances = 0, []
    if len(ref) and len(pred):
        distance = cdist(ref, pred)
        valid = distance <= radius
        # Cardinality dominates distance, preventing a short pair stealing two valid matches.
        penalty = min(len(ref), len(pred)) + 1
        cost = np.where(valid, distance / radius, penalty)
        ii, jj = linear_sum_assignment(cost)
        matched = valid[ii, jj]
        distances = distance[ii[matched], jj[matched]].tolist()
        tp = int(matched.sum())
    fp, fn = len(pred) - tp, len(ref) - tp
    return {
        "reference_count": len(ref), "predicted_count": len(pred),
        "signed_count_error": len(pred) - len(ref),
        "absolute_count_error": abs(len(pred) - len(ref)),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / len(pred) if len(pred) else float(not len(ref)),
        "recall": tp / len(ref) if len(ref) else float(not len(pred)),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.,
        "mean_matched_distance_pixels": float(np.mean(distances)) if distances else None,
        "matching_radius_pixels": radius,
    }
