"""Local nuclei inspection interface."""

import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import tifffile

from microscopy_benchmark.app_logic import analyze_upload
from microscopy_benchmark.config import BaselineConfig, StarDistConfig
from microscopy_benchmark.pretrained import load_stardist_model
from microscopy_benchmark.visualization import render_overlay

st.set_page_config(page_title="LabLens", layout="wide")
st.title("LabLens")
st.caption("Research use only; not for clinical diagnosis.")
mode = st.radio(
    "Source",
    ["Multichannel confocal", "Batch Analytics", "Upload", "Prepared dataset", "Frozen results"],
    key="source_mode",
)

if mode == "Multichannel confocal":
    from microscopy_benchmark.multichannel_ui import render_multichannel

    render_multichannel()
    st.stop()

if mode == "Batch Analytics":
    from microscopy_benchmark.batch_analytics_ui import render_batch_analytics

    render_batch_analytics()
    st.stop()


@st.cache_resource
def pretrained_model():
    return load_stardist_model()


def inspect(path, reference, channel):
    config = BaselineConfig(
        threshold_method=st.selectbox("Threshold", ["global_otsu", "local"]),
        min_object_size=st.number_input("Minimum object size", 1, 10000, 32),
        marker_min_distance=st.number_input("Marker separation", 1, 100, 5),
    )
    use_stardist = st.checkbox("Include pretrained StarDist (downloads model on first use)")
    if st.button("Analyze"):
        model = pretrained_model() if use_stardist else None
        star_config = (
            StarDistConfig(
                percentile_low=1,
                percentile_high=99.8,
                probability_threshold=float(model.thresholds.prob),
                nms_threshold=float(model.thresholds.nms),
            )
            if model
            else None
        )
        result = analyze_upload(
            path,
            reference_path=reference,
            channel=channel,
            baseline_config=config,
            stardist_config=star_config,
            model=model,
        )
        st.info(result["provenance_status"])
        if not result["benchmark_eligible"]:
            st.warning("JPEG is lossy and excluded from benchmark analysis.")
        st.image(result["image"].astype(float), caption="Original intensities", clamp=True)
        for method in ("baseline", "stardist"):
            if method not in result:
                continue
            entry = result[method]
            st.subheader(f"{method}: {entry['count']} nuclei")
            reference_labels = result["reference"]
            if reference_labels is None:
                import numpy as np

                reference_labels = np.zeros(result["image"].shape, dtype=np.int32)
            figure = render_overlay(result["image"], reference_labels, entry["labels"])
            st.pyplot(figure)
            plt.close(figure)
            st.json(entry["config"])
            if entry["metrics"] is not None:
                st.json(entry["metrics"])
            st.download_button(
                f"Download {method} labels",
                entry["mask_bytes"],
                file_name=f"{method}.tif",
                mime="image/tiff",
            )


try:
    if mode == "Frozen results":
        folder = st.text_input("Completed frozen run directory")
        if folder:
            root = Path(folder)
            st.info("Frozen results: read-only")
            st.json(json.loads((root / "status.json").read_text()))
            st.dataframe(pd.read_csv(root / "per-image.csv"))
            st.json(json.loads((root / "aggregate.json").read_text()))
            st.json(json.loads((root / "provenance.json").read_text()))
            masks = sorted(root.glob("*/*.tif"))
            if masks:
                mask = st.selectbox("Saved prediction", masks)
                st.write("Shape:", tifffile.imread(mask).shape)
                st.download_button("Download saved labels", mask.read_bytes(), file_name=mask.name)
    else:
        selected_channel = st.selectbox("Channel (required for RGB)", ["Grayscale", 0, 1, 2])
        channel = None if selected_channel == "Grayscale" else int(selected_channel)
        if mode == "Upload":
            uploaded = st.file_uploader("Image", type=["tif", "tiff", "png", "jpg", "jpeg"])
            reference = st.file_uploader("Optional BBBC039 color reference", type=["png"])
            if uploaded:
                with tempfile.TemporaryDirectory(prefix="nuclei-upload-") as temporary:
                    path = Path(temporary) / ("image" + Path(uploaded.name).suffix)
                    path.write_bytes(uploaded.getvalue())
                    ref = None
                    if reference:
                        ref = Path(temporary) / "reference.png"
                        ref.write_bytes(reference.getvalue())
                    inspect(path, ref, channel)
        else:
            location = st.text_input("Prepared manifest path")
            if location:
                manifest_path = Path(location)
                manifest = json.loads(manifest_path.read_text())
                rows = [row for row in manifest["images"] if row["official_split"] == "train"]
                identifier = st.selectbox("Training image", [row["image_id"] for row in rows])
                row = next(row for row in rows if row["image_id"] == identifier)
                root = Path(
                    manifest.get("image_root", manifest_path.parents[2] / "prepared" / "BBBC039")
                )
                inspect(root / row["image_path"], root / row["mask_path"], channel)
except (OSError, ValueError, RuntimeError, KeyError) as error:
    st.error(str(error))
