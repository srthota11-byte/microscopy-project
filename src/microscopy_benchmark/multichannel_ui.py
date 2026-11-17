"""Local Streamlit workflow for configurable native-plane confocal analysis."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tifffile

from microscopy_benchmark.config import BaselineConfig
from microscopy_benchmark.detection import validate_reference
from microscopy_benchmark.measurements import analyze_plane
from microscopy_benchmark.multichannel import (
    bundle_run,
    export_selected_plane,
    load_selected_plane,
    run_multichannel,
    verify_source_sha256,
)
from microscopy_benchmark.panels import (
    AnalysisSettings,
    Marker,
    MarkerSettings,
    PanelConfig,
    RectROI,
    display_scale,
    load_panel,
    request_fingerprint,
)
from microscopy_benchmark.trained_candidates import build_trained_comparison, run_trained_candidates
from microscopy_benchmark.volume_io import inspect_volume, read_plane, read_projection

PROJECT = Path(__file__).resolve().parents[2]
ROLES = ["nuclei", "cell_signal", "puncta", "regional", "intensity"]


def local_path(value: str) -> Path:
    value = value.strip().strip('"')
    if os.name != "nt" and len(value) > 2 and value[1:3] in {":\\", ":/"}:
        value = f"/mnt/{value[0].lower()}/" + value[3:].replace("\\", "/")
    return Path(value).expanduser().resolve()


@st.cache_data(max_entries=12, show_spinner=False)
def _plane(path, revision, channel, selection):
    return read_plane(Path(path), channel=channel, **selection)


def _rectangle_editor(prefix, width, height):
    cols = st.columns(4)
    values = {}
    for column, name, default, maximum in zip(
        cols,
        ("x0", "y0", "x1", "y1"),
        (0, 0, width, height),
        (width - 1, height - 1, width, height),
        strict=True,
    ):
        values[name] = column.number_input(
            name, min_value=0, max_value=maximum, value=default, key=f"{prefix}_{name}"
        )
    return RectROI(**values)


def _axis(name, size, default=0):
    if size > 1:
        return st.slider(f"{name} index (0-based)", 0, size - 1, default, key=f"mc_{name.lower()}")
    st.caption(f"{name}: one available")
    return 0


def _settings_editor(info, preset):
    preset_identity = (preset.model_dump_json(), info.sizes["C"])
    if st.session_state.get("mc_preset_identity") != preset_identity:
        prefixes = (
            "mc_name_",
            "mc_channel_",
            "mc_roles_",
            "mc_threshold_",
            "mc_detector_",
            "mc_smoothing_",
            "mc_background_scale_",
            "mc_lowratio_",
            "mc_peakdistance_",
            "mc_manual_",
            "mc_area_",
            "mc_bg_",
            "mc_bg_rect_",
        )
        for key in list(st.session_state):
            if key.startswith(prefixes) or key in {
                "mc_confirmed",
                "mc_marker_count",
                "mc_compartment",
            }:
                del st.session_state[key]
        st.session_state["mc_preset_identity"] = preset_identity
    with st.expander("Marker panel & analysis settings", expanded=False):
        st.caption("Marker names and roles are editable. Assign each source channel at most once.")
        confirmed = st.checkbox(
            "Mentor has confirmed this channel mapping",
            value=preset.mapping_confirmed,
            key="mc_confirmed",
        )
        count = st.number_input(
            "Number of marker entries", 1, 16, len(preset.markers), key="mc_marker_count"
        )
        markers, options = [], {}
        if st.button("Apply candidate starting points (unvalidated)", key="mc_candidate_defaults"):
            for i, marker in enumerate(preset.markers):
                detector = (
                    "process_hysteresis"
                    if "cell_signal" in marker.roles
                    else ("puncta_watershed" if "puncta" in marker.roles else "regional_smooth")
                )
                st.session_state[f"mc_detector_{i}"] = detector
                st.session_state[f"mc_threshold_{i}"] = "robust_otsu"
                st.session_state[f"mc_area_{i}"] = 4 if "puncta" in marker.roles else 16
            st.session_state["mc_nuc_method"] = "baseline"
        for i in range(count):
            original = (
                preset.markers[i] if i < len(preset.markers) else Marker(name=f"Marker {i + 1}")
            )
            st.markdown(f"**Marker {i + 1}**")
            a, b = st.columns(2)
            name = a.text_input("Marker name", original.name, key=f"mc_name_{i}")
            choices = [None, *range(info.sizes["C"])]
            initial = original.channel if original.channel in choices else None
            channel = b.selectbox(
                "Source channel",
                choices,
                index=choices.index(initial),
                format_func=lambda c: (
                    "Unassigned"
                    if c is None
                    else f"{c}: "
                    + (info.channel_names[c] if c < len(info.channel_names) else "unnamed")
                ),
                key=f"mc_channel_{i}",
            )
            roles = st.multiselect(
                "Analysis roles", ROLES, list(original.roles), key=f"mc_roles_{i}"
            )
            markers.append(Marker(name=name, channel=channel, roles=roles))
            if "nuclei" in roles:
                st.caption(
                    "Nuclear detection uses the separate Nuclei method controls below; "
                    "signal controls here apply to non-nuclear roles."
                )
            detector = st.selectbox(
                "Signal detection method",
                ["threshold", "process_hysteresis", "puncta_watershed", "regional_smooth"],
                key=f"mc_detector_{i}",
            )
            smoothing, background_scale, low_ratio, peak_distance = 0.8, 12.0, 0.45, 3
            if detector != "threshold":
                st.caption(
                    "Candidate processing affects segmentation only; intensity measurements use "
                    "the original data. Manual thresholds below use processed intensity units."
                )
                smoothing = st.number_input(
                    "Smoothing sigma (pixels)", 0.0, 20.0, 0.8, key=f"mc_smoothing_{i}"
                )
                background_scale = st.number_input(
                    "Broad background sigma (pixels; 0 disables)",
                    0.0,
                    100.0,
                    12.0,
                    key=f"mc_background_scale_{i}",
                )
                low_ratio = st.slider(
                    "Weak/strong threshold ratio", 0.05, 1.0, 0.45, key=f"mc_lowratio_{i}"
                )
                peak_distance = st.number_input(
                    "Punctum peak separation (pixels)", 1, 100, 3, key=f"mc_peakdistance_{i}"
                )
            method = st.selectbox(
                "Threshold", ["otsu", "robust_otsu", "manual"], key=f"mc_threshold_{i}"
            )
            manual = (
                st.number_input(
                    "Manual threshold ("
                    + ("native" if detector == "threshold" else "processed")
                    + " intensity)",
                    value=100.0,
                    key=f"mc_manual_{i}",
                )
                if method == "manual"
                else None
            )
            area = st.number_input(
                "Minimum signal-region area (pixels)", 1, 1000000, 16, key=f"mc_area_{i}"
            )
            background = st.number_input(
                "Subtract background intensity", value=0.0, key=f"mc_bg_{i}"
            )
            background_roi = None
            if st.checkbox("Estimate background from a rectangle", key=f"mc_bg_roi_{i}"):
                background_roi = _rectangle_editor(
                    f"mc_bg_rect_{i}", info.sizes["X"], info.sizes["Y"]
                )
            options[name] = MarkerSettings(
                detection_method=detector,
                smoothing_sigma=smoothing,
                background_sigma=background_scale,
                low_threshold_ratio=low_ratio,
                marker_distance=peak_distance,
                threshold_method=method,
                manual_threshold=manual,
                min_area=area,
                background=background,
                background_roi=background_roi,
            )
        panel = PanelConfig(name=preset.name, markers=markers, mapping_confirmed=confirmed)
        assigned = [m.name for m in markers if m.channel is not None]
        options = {name: value for name, value in options.items() if name in assigned}
        compartment = st.selectbox(
            "Compartment for spatial associations",
            [None, *assigned],
            format_func=lambda v: v or "No compartment",
            key="mc_compartment",
        )
        roi = None
        if st.checkbox("Restrict analysis to a rectangle", key="mc_use_roi"):
            roi = _rectangle_editor("mc_roi", info.sizes["X"], info.sizes["Y"])
        st.caption(
            "Nuclei use watershed settings below; signal thresholds above apply to other roles."
        )
        nucleus_size = st.number_input("Nucleus minimum area", 1, 100000, 32, key="mc_nuc_area")
        distance = st.number_input("Nucleus marker separation", 1, 100, 5, key="mc_nuc_distance")
        nuclei_method = st.selectbox(
            "Nuclei method", ["baseline", "smoothed_baseline", "stardist"], key="mc_nuc_method"
        )
        if nuclei_method == "stardist":
            st.caption("Optional model weights download only when you click the load button.")
            if st.button("Load / download pretrained StarDist", key="mc_load_model"):
                from microscopy_benchmark.pretrained import load_stardist_model

                st.session_state["mc_model"] = load_stardist_model()
        settings = AnalysisSettings(
            roi=roi,
            marker_settings=options,
            compartment_marker=compartment,
            nuclei=BaselineConfig(
                threshold_method="global_otsu",
                min_object_size=nucleus_size,
                marker_min_distance=distance,
            ),
            nuclei_method=nuclei_method,
        )
        st.download_button(
            "Save panel JSON",
            panel.model_dump_json(indent=2),
            "panel.json",
            mime="application/json",
            key="mc_save_panel",
        )
    return panel, settings


def _render_results(result, channels, contrast):
    st.success("Analysis ready • experimental measurements")
    st.dataframe(pd.DataFrame(result["summaries"]), width="stretch", hide_index=True)
    tabs = st.tabs(["Detection overlays", "Objects", "Spatial associations"])
    with tabs[0]:
        columns = st.columns(2)
        from skimage.segmentation import find_boundaries

        for i, (name, labels) in enumerate(result["masks"].items()):
            display = display_scale(channels[name], *contrast)
            rgb = np.repeat(display[..., None], 3, axis=2)
            rgb[find_boundaries(labels)] = (1, 0, 1)
            columns[i % 2].image(
                rgb, caption=f"{name} • magenta: detected boundaries", width="stretch"
            )
    with tabs[1]:
        st.dataframe(pd.DataFrame(result["objects"]), width="stretch", hide_index=True)
    with tabs[2]:
        st.caption(
            "Selected-plane spatial association; not evidence of uptake or molecular interaction."
        )
        st.dataframe(pd.DataFrame(result["associations"]), width="stretch", hide_index=True)
    st.download_button(
        "Download image summary CSV",
        pd.DataFrame(result["summaries"]).to_csv(index=False),
        "image-summary.csv",
        mime="text/csv",
        key="mc_summary_download",
    )


def render_multichannel():
    st.subheader("Multichannel confocal workspace")
    st.caption("Local files • native 2D measurements • full z-stack viewing")
    data_dir = os.getenv("LABLENS_DATA_DIR")
    defaults = ""
    if data_dir:
        defaults = "\n".join(str(p) for p in sorted(local_path(data_dir).glob("*.nd2")))
    text = st.text_area(
        "Local ND2 or OME-TIFF paths (one file per line)",
        value=defaults,
        key="mc_paths_text",
        height=110,
    )
    st.caption("Windows paths are accepted in WSL. Files stay on this computer.")
    if st.button("Open files", key="mc_open", type="primary"):
        try:
            paths = [local_path(line) for line in text.splitlines() if line.strip()]
            if not paths:
                raise ValueError("Enter at least one local file path.")
            for path in paths:
                inspect_volume(path)
            st.session_state["mc_paths"] = [str(path) for path in paths]
            st.session_state.pop("mc_result", None)
            st.session_state.pop("mc_bundle", None)
            st.session_state.pop("mc_trained_result", None)
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Cannot open files: {error}")
            return
    paths = st.session_state.get("mc_paths")
    if not paths:
        st.info("Open local files to begin. Original files are read-only.")
        return
    try:
        path = Path(
            st.selectbox("Active image", paths, format_func=lambda v: Path(v).name, key="mc_active")
        )
        series = st.number_input("Series / scene index", min_value=0, value=0, key="mc_series")
        info = inspect_volume(path, series=series)
        a, b, c = st.columns(3)
        a.metric("Channels", info.sizes["C"])
        b.metric("Z planes", info.sizes["Z"])
        c.metric("Plane size", f"{info.sizes['X']} × {info.sizes['Y']}")
        calibration = (
            f"{info.pixel_size_um[0]:.4f} × {info.pixel_size_um[1]:.4f} µm/pixel"
            if info.pixel_size_um
            else "XY calibration unknown; pixel units"
        )
        st.caption(
            f"{info.dtype} • {calibration} • Z step: {info.z_step_um} µm • "
            f"{info.objective or 'Objective unknown'}"
        )
        selection = {
            "series": series,
            "z": _axis("Z", info.sizes["Z"], info.sizes["Z"] // 2),
            "time": _axis("Time", info.sizes["T"]),
            "position": _axis("Position", info.sizes["P"]),
        }
        preset_name = st.selectbox(
            "Panel preset",
            ["lab-provisional", "tau-template", "glia-template", "at8-hcar2"],
            format_func=lambda name: "AT8 + HCAR2" if name == "at8-hcar2" else name,
            key="mc_preset",
        )
        preset = load_panel(PROJECT / "configs" / "panels" / f"{preset_name}.json")
        uploaded_panel = st.file_uploader(
            "Or load a saved panel JSON", type=["json"], key="mc_panel_upload"
        )
        if uploaded_panel is not None:
            preset = PanelConfig.model_validate_json(uploaded_panel.getvalue())
        panel, settings = _settings_editor(info, preset)
        if any(marker.name.casefold() in {"at8", "hcar2"} for marker in panel.markers):
            st.caption(
                "Assign mouse anti-AT8 and rabbit anti-HCAR2 using your acquisition notes. "
                "Signal area and intensity are exploratory. The overlays use image thresholds "
                "and region counts describe connected signal."
            )
        if not panel.mapping_confirmed:
            st.warning("Provisional channel mapping — confirm marker identities with your mentor.")
        st.caption(
            "All analyses remain experimental_unvalidated, including confirmed channel mappings."
        )
        fingerprint = request_fingerprint(path, selection, panel, settings)
        contrast = st.slider(
            "Display percentile range", 0.0, 100.0, (1.0, 99.8), step=0.1, key="mc_contrast"
        )
        if contrast[0] >= contrast[1]:
            st.error("Display high percentile must exceed the low percentile.")
            return
        assigned = [m for m in panel.markers if m.channel is not None]
        revision = (path.stat().st_size, path.stat().st_mtime_ns)
        channels = {m.name: _plane(str(path), revision, m.channel, selection) for m in assigned}
        preview_mode = st.radio(
            "Preview",
            ["Selected plane", "Maximum projection (display only)"],
            horizontal=True,
            key="mc_preview_mode",
        )
        preview = channels
        if preview_mode != "Selected plane":
            if st.button("Generate display projection", key="mc_project"):
                projected = {
                    m.name: read_projection(
                        path,
                        channel=m.channel,
                        time=selection["time"],
                        position=selection["position"],
                        series=series,
                    )
                    for m in assigned
                }
                st.session_state["mc_projection"] = (fingerprint, projected)
            stored = st.session_state.get("mc_projection")
            preview = stored[1] if stored and stored[0] == fingerprint else {}
            st.info("Projection is for display. Analyze always uses the selected native Z plane.")
        columns = st.columns(2)
        colors = [(0.25, 0.4, 1), (0, 1, 0.3), (1, 0.15, 0.1), (1, 0, 1)]
        merged = np.zeros((info.sizes["Y"], info.sizes["X"], 3), dtype=np.float32)
        for i, (name, image) in enumerate(preview.items()):
            display = display_scale(image, *contrast)
            columns[i % 2].image(display, caption=name, clamp=True, width="stretch")
            merged += display[..., None] * colors[i % len(colors)]
        if preview:
            st.image(
                np.clip(merged, 0, 1),
                caption="Merged display • independently scaled channels",
                width="stretch",
            )
        analyze_clicked = st.button(
            "Analyze selected plane", key="mc_analyze", type="primary", disabled=not assigned
        )
        compare_clicked = st.button(
            "Compare original baseline with current settings",
            key="mc_compare",
            disabled=not assigned,
        )
        if analyze_clicked or compare_clicked:
            st.session_state.pop("mc_bundle", None)
            analysis_info, analysis_channels, source_sha256 = load_selected_plane(
                path, panel, selection
            )
            if request_fingerprint(path, selection, panel, settings) != fingerprint:
                raise ValueError("Source image changed while loading the plane. Analyze again.")
            result = analyze_plane(
                analysis_channels,
                panel,
                settings,
                pixel_size_um=analysis_info.pixel_size_um,
                significant_bits=analysis_info.significant_bits,
                model=st.session_state.get("mc_model"),
            )
            if compare_clicked:
                baseline = analyze_plane(
                    analysis_channels,
                    panel,
                    AnalysisSettings(roi=settings.roi),
                    pixel_size_um=analysis_info.pixel_size_um,
                    significant_bits=analysis_info.significant_bits,
                )
                st.session_state["mc_comparison"] = {
                    "fingerprint": fingerprint,
                    "baseline": baseline,
                    "candidate": result,
                }
            else:
                st.session_state.pop("mc_comparison", None)
            st.session_state["mc_result"] = {
                "fingerprint": fingerprint,
                "result": result,
                "info": analysis_info,
                "channels": analysis_channels,
                "source_sha256": source_sha256,
            }
        comparison = st.session_state.get("mc_comparison")
        if comparison and comparison["fingerprint"] == fingerprint:
            with st.expander("Before / after comparison", expanded=True):
                st.info(
                    "Differences between methods are not accuracy scores. "
                    "Candidate settings still require reference review."
                )
                from skimage.segmentation import find_boundaries

                for name, plane in st.session_state["mc_result"]["channels"].items():
                    st.write(name)
                    columns = st.columns(3)
                    native = display_scale(plane, *contrast)
                    columns[0].image(native, caption="Native plane", width="stretch")
                    for column, key in zip(columns[1:], ("baseline", "candidate"), strict=True):
                        rgb = np.repeat(native[..., None], 3, axis=2)
                        rgb[find_boundaries(comparison[key]["masks"][name])] = (1, 0, 1)
                        column.image(rgb, caption=key, width="stretch")
        with st.expander("Trained DAPI and Iba1 comparison (experimental)"):
            st.caption(
                "Compares the original defaults with the trained models on the full selected "
                "Z plane. The comparison uses a fixed display contrast."
            )
            st.info(
                "DAPI outlines show predicted nuclei. Iba1 rings mark predicted cell centers. "
                "The original Iba1 view shows stained regions. Lab accuracy is still unknown."
            )
            roles = {"DAPI": "nuclei", "Iba1": "cell_signal"}
            markers = {
                m.name: m for m in assigned if m.name in roles and roles[m.name] in m.roles
            }
            ready = (
                panel.mapping_confirmed and set(markers) == set(roles)
                and "nuclei" not in markers["Iba1"].roles
            )
            confirmed = False
            if ready:
                comparison_panel = panel.model_copy(update={"markers": tuple(markers.values())})
                defaults = AnalysisSettings()
                mapping = request_fingerprint(
                    path, {"series": series, "position": selection["position"]},
                    comparison_panel, defaults,
                )
                comparison_key = request_fingerprint(path, selection, comparison_panel, defaults)
                confirmed = st.checkbox(
                    f"Use DAPI channel {markers['DAPI'].channel} and Iba1 channel "
                    f"{markers['Iba1'].channel} for this image",
                    key=f"mc_trained_mapping_{mapping}",
                )
            else:
                st.caption("Confirm DAPI as nuclei and Iba1 as cell signal in the marker panel.")
            if st.button(
                "Compare trained models on this plane", key="mc_trained", disabled=not confirmed
            ):
                st.session_state.pop("mc_trained_result", None)
                with st.spinner("Running the two local models…"):
                    try:
                        native = {name: channels[name] for name in markers}
                        predictions, provenance = run_trained_candidates(PROJECT, native)
                        trained = build_trained_comparison(
                            native, comparison_panel, predictions, provenance,
                            path, selection, info, revision,
                        )
                        st.session_state["mc_trained_result"] = trained | {
                            "fingerprint": comparison_key
                        }
                    except (OSError, ValueError, RuntimeError, KeyError) as error:
                        st.error(f"Cannot compare trained models: {error}")
            trained = st.session_state.get("mc_trained_result")
            if confirmed and trained and trained["fingerprint"] == comparison_key:
                for views in trained["panels"].values():
                    for column, (caption, png) in zip(st.columns(3), views.items(), strict=True):
                        column.image(png, caption=caption, width="stretch")
                st.download_button(
                    "Download trained comparison ZIP", trained["bundle"],
                    file_name=f"{path.stem}-z{selection['z']}-trained-comparison.zip",
                    mime="application/zip", key="mc_trained_zip",
                )
        stored = st.session_state.get("mc_result")
        if stored:
            if stored["fingerprint"] != fingerprint:
                st.warning(
                    "Results are stale: file, plane, panel or settings changed. Analyze again."
                )
            else:
                _render_results(stored["result"], stored["channels"], contrast)
                from microscopy_benchmark.annotation_ui import render_annotation

                render_annotation(
                    stored["channels"],
                    stored["result"],
                    path,
                    selection,
                    panel,
                    settings,
                    fingerprint,
                    PROJECT,
                    source_sha256=stored["source_sha256"],
                )
                with st.expander("Validate against a reviewed reference mask"):
                    st.caption(
                        "Use a full-plane, aligned TIFF mask for this exact file/Z slice. "
                        "Binary masks evaluate foreground only; integer instance labels evaluate "
                        "object detection. Do not use a prediction as ground truth."
                    )
                    reference_path = st.text_input(
                        "Local reviewed reference TIFF", key="mc_ref_path"
                    )
                    reference_kind = st.selectbox(
                        "Reference type", ["foreground", "instances"], key="mc_ref_kind"
                    )
                    reference_marker = st.selectbox(
                        "Reference marker", list(channels), key="mc_ref_marker"
                    )
                    if st.button("Evaluate reference", key="mc_validate"):
                        verify_source_sha256(path, stored["source_sha256"])
                        ref_path = local_path(reference_path)
                        reference = tifffile.imread(ref_path)
                        report = {
                            "scope": "user-provided reference; selected plane only",
                            "marker": reference_marker,
                            "source": str(path),
                            "selection": selection,
                            "panel": panel.model_dump(mode="json"),
                            "settings": settings.model_dump(mode="json"),
                            "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
                        }
                        report["source_sha256"] = stored["source_sha256"]
                        evaluation_roi = np.ones(reference.shape, dtype=bool)
                        if settings.roi is not None:
                            evaluation_roi[:] = False
                            rect = settings.roi
                            evaluation_roi[rect.y0 : rect.y1, rect.x0 : rect.x1] = True
                        predictions = {"current": stored["result"]}
                        if comparison and comparison["fingerprint"] == fingerprint:
                            predictions = {k: comparison[k] for k in ("baseline", "candidate")}
                            report["baseline_settings"] = AnalysisSettings(
                                roi=settings.roi
                            ).model_dump(mode="json")
                        report["metrics"] = {
                            key: validate_reference(
                                reference,
                                value["masks"][reference_marker],
                                kind=reference_kind,
                                roi=evaluation_roi,
                            )
                            for key, value in predictions.items()
                        }
                        st.json(report)
                        st.download_button(
                            "Download reference validation JSON",
                            json.dumps(report, indent=2),
                            "reference-validation.json",
                            mime="application/json",
                        )
                output = st.text_input(
                    "Export folder", str(PROJECT / "results" / "multichannel-ui"), key="mc_output"
                )
                if st.button("Export selected plane + QC bundle", key="mc_export"):
                    st.session_state.pop("mc_bundle", None)
                    run = None
                    try:
                        run = export_selected_plane(
                            stored["info"],
                            selection,
                            panel,
                            settings,
                            local_path(output),
                            channels=stored["channels"],
                            result=stored["result"],
                            fingerprint=stored["fingerprint"],
                            source_sha256=stored["source_sha256"],
                        )
                        bundle = bundle_run(run)
                    except Exception as error:
                        if run is None:
                            st.error(f"Could not export selected plane: {error}")
                        else:
                            st.error(
                                f"Could not create result ZIP: {error}. Local files are in {run}"
                            )
                    else:
                        st.session_state["mc_bundle"] = (fingerprint, bundle, str(run))
                saved = st.session_state.get("mc_bundle")
                if saved and saved[0] == fingerprint:
                    st.success(f"Saved locally: {saved[2]}")
                    st.download_button(
                        "Download result ZIP",
                        saved[1],
                        "multichannel-results.zip",
                        mime="application/zip",
                        key="mc_zip_download",
                    )
        with st.expander("Batch export all opened files"):
            st.caption(
                "Runs sequentially using the same panel/settings, one native plane per file."
            )
            policy = st.selectbox("Batch Z policy", ["middle", "index"], key="mc_batch_policy")
            batch_output = st.text_input(
                "Batch export folder",
                str(PROJECT / "results" / "multichannel-batch"),
                key="mc_batch_output",
            )
            if st.button("Run batch", key="mc_batch", disabled=not assigned):
                run = run_multichannel(
                    paths,
                    panel,
                    settings,
                    local_path(batch_output),
                    plane_policy=policy,
                    **selection,
                    model=st.session_state.get("mc_model"),
                )
                st.session_state["mc_batch_run"] = str(run)
            if st.session_state.get("mc_batch_run"):
                run = Path(st.session_state["mc_batch_run"])
                st.json(json.loads((run / "status.json").read_text()))
    except FileNotFoundError as error:
        st.error(f"Source or required file is unavailable: {error}")
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as error:
        st.error(f"Cannot analyze this selection: {error}")
