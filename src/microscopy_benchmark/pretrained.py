"""Controlled adapter for the registered pretrained StarDist fluorescence model."""

from __future__ import annotations

import importlib.metadata
import json
from typing import TYPE_CHECKING, Literal

import numpy as np
from skimage.segmentation import relabel_sequential

from microscopy_benchmark.config import StarDistConfig

if TYPE_CHECKING:
    from stardist.models import StarDist2D

STARDIST_MODEL_IDENTIFIER = "2D_versatile_fluo"
STARDIST_MODEL_URL = (
    "https://github.com/stardist/stardist-models/releases/download/v0.1/"
    "python_2D_versatile_fluo.zip"
)
STARDIST_MODEL_SHA256 = "4ad678d0758eed6e55625f1b5ae30771e59adb79f1239e09b9772eac8846c3dd"
_DEVICE_VERIFICATION_COMMAND = (
    'python -c "import tensorflow as tf; '
    "print(tf.config.list_physical_devices('CPU')); "
    "print(tf.config.list_physical_devices('GPU'))\""
)
_STARDIST_INSTALL = "Install optional StarDist dependencies with uv sync --locked --extra stardist."


def verify_tensorflow_device(
    requested_mode: Literal["cpu", "gpu"],
) -> dict[str, object]:
    """Verify the requested TensorFlow execution mode and return auditable proof."""
    if requested_mode not in {"cpu", "gpu"}:
        raise ValueError(f"Unsupported execution mode: {requested_mode}")

    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(_STARDIST_INSTALL) from error

    devices = {
        kind.lower(): [
            str(getattr(device, "name", device))
            for device in tf.config.list_physical_devices(kind)
        ]
        for kind in ("CPU", "GPU")
    }
    if requested_mode == "gpu" and not devices["gpu"]:
        raise RuntimeError("TensorFlow did not detect a GPU in the project environment")

    return {
        "execution_mode": requested_mode,
        "physical_devices": devices,
        "versions": {
            "tensorflow": tf.__version__,
            "stardist": importlib.metadata.version("stardist"),
        },
        "model": {
            "identifier": STARDIST_MODEL_IDENTIFIER,
            "archive_url": STARDIST_MODEL_URL,
            "sha256": STARDIST_MODEL_SHA256,
        },
        "verification": {
            "command": _DEVICE_VERIFICATION_COMMAND,
            "output": json.dumps(devices, sort_keys=True),
        },
    }


def load_stardist_model() -> StarDist2D:
    """Load only the registered fluorescence-nuclei pretrained model."""
    try:
        from stardist.models import StarDist2D
    except ImportError as error:
        raise RuntimeError(_STARDIST_INSTALL) from error
    return StarDist2D.from_pretrained(STARDIST_MODEL_IDENTIFIER)


def segment_stardist(
    image: np.ndarray,
    config: StarDistConfig,
    model: StarDist2D,
) -> np.ndarray:
    """Normalize a copy, predict instances, and return consecutive int32 labels."""
    source = np.asarray(image)
    if source.ndim != 2:
        raise ValueError(f"StarDist segmentation requires a 2D image, got {source.ndim}D")
    working = source.astype(np.float32, copy=True)
    if not np.isfinite(working).all():
        raise ValueError("StarDist segmentation requires finite intensities")

    from csbdeep.utils import normalize

    normalized = normalize(
        working,
        config.percentile_low,
        config.percentile_high,
        axis=None,
    )
    try:
        prediction = model.predict_instances(
            normalized,
            prob_thresh=config.probability_threshold,
            nms_thresh=config.nms_threshold,
        )
    except Exception as error:
        raise RuntimeError(f"StarDist prediction failed: {error}") from error

    labels = np.asarray(prediction[0])
    if labels.ndim != 2 or labels.shape != source.shape:
        raise RuntimeError(
            "StarDist prediction returned an invalid label shape: "
            f"expected {source.shape}, got {labels.shape}"
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise RuntimeError(f"StarDist prediction returned non-integer labels: {labels.dtype}")
    consecutive, _, _ = relabel_sequential(labels)
    return consecutive.astype(np.int32, copy=False)

