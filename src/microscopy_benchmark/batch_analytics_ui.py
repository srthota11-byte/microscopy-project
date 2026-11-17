"""Streamlit views and downloads for local batch analytics."""

import json

import streamlit as st

from microscopy_benchmark.batch_analytics import (
    AGGREGATION_RULES,
    SCHEMA_VERSION,
    load_batch,
    summarize_specimens,
)
from microscopy_benchmark.experiment_registry_ui import render_registry
from microscopy_benchmark.multichannel_ui import local_path


def render_batch_analytics():
    st.subheader("Batch Analytics")
    st.caption(
        "Import existing multichannel run folders containing status.json and provenance.json. "
        "Extract result ZIPs locally first."
    )
    paths = st.text_area("Run folders, one per line", key="ba_runs")
    manifest = st.text_input("Optional specimen manifest CSV path", key="ba_manifest")
    if st.button("Import runs", type="primary", key="ba_import"):
        st.session_state.pop("ba_batch", None)
        try:
            directories = [local_path(line) for line in paths.splitlines() if line.strip()]
            if not directories:
                raise ValueError("Enter at least one run folder.")
            st.session_state["ba_batch"] = load_batch(
                directories, local_path(manifest) if manifest.strip() else None
            )
        except (OSError, ValueError) as error:
            st.error(f"Could not import batch. {error}")
    batch = st.session_state.get("ba_batch")
    with st.expander("Experiment registry"):
        render_registry(batch)
    if batch is None:
        return

    status_counts = batch.qc["status"].value_counts().to_dict()
    totals = st.columns(4)
    totals[0].metric("Recognized runs", len(batch.runs))
    totals[1].metric("Included export items", status_counts.get("included", 0))
    totals[2].metric("Failed or invalid records",
                     status_counts.get("failed", 0) + status_counts.get("invalid", 0))
    totals[3].metric("Duplicates or conflicts",
                     status_counts.get("duplicate", 0) + status_counts.get("conflict", 0))
    with st.expander("Import and quality-control log", expanded=batch.images.empty):
        st.dataframe(batch.qc, hide_index=True)
        _download_csv("Download import QC CSV", batch.qc, "batch-qc.csv")
    if batch.images.empty:
        st.info("No valid measurements were included. Review the import log.")
        return

    images = batch.images
    filters = {}
    for column, label in (
        ("specimen_id", "Specimen"), ("group", "Group"), ("region", "Brain region"),
        ("staining_batch", "Staining batch"), ("marker", "Marker"),
    ):
        chosen = st.multiselect(label, sorted(images[column].dropna().unique()), key=f"ba_{column}")
        if chosen:
            images = images.loc[images[column].isin(chosen)]
            filters[column] = chosen
    cohort = st.selectbox(
        "Compatibility cohort",
        [None, *sorted(images["cohort_id"].unique())],
        format_func=lambda value: value[:12] if value else "All cohorts, kept separate",
        key="ba_cohort",
    )
    if cohort is not None:
        images = images.loc[images["cohort_id"].eq(cohort)]
        filters["cohort_id"] = cohort
    if images.empty:
        st.info("No measurements match the selected filters.")
        return
    keys = images[["record_id", "marker"]]
    objects = batch.objects.merge(keys, on=["record_id", "marker"], how="inner")
    specimens = summarize_specimens(images)
    selected = {
        "image_fields": images["image_id"].nunique(),
        "specimens_with_manifest": images["specimen_id"].nunique(),
        "animals_with_manifest": images["animal_id"].nunique(),
        "cohorts": images["cohort_id"].nunique(),
    }
    counts = st.columns(4)
    for column, (label, value) in zip(counts, selected.items(), strict=True):
        column.metric(label.replace("_", " ").capitalize(), value)
    st.caption("Field and specimen counts can include repeated observations from the same animal.")
    st.caption(
        f"{images['qc_flags'].ne('').sum()} image–marker rows have QC flags. "
        "Matching export settings cannot verify comparable staining or imaging exposure."
    )
    image_view, object_view, specimen_view = st.tabs(
        ["Image–marker measurements", "Pixel-based object measurements", "Specimen summaries"]
    )
    with image_view:
        st.dataframe(images, hide_index=True)
        _download_csv("Download image CSV", images, "batch-images.csv")
    with object_view:
        st.dataframe(objects, hide_index=True)
        _download_csv("Download object CSV", objects, "batch-objects.csv")
    with specimen_view:
        st.caption(AGGREGATION_RULES)
        if specimens.empty:
            st.info("Provide matching specimen manifest rows to calculate specimen summaries.")
        else:
            if specimens["cohort_id"].nunique() == specimens["marker"].nunique() == 1:
                st.caption("Positive fraction by specimen for the selected marker and cohort.")
                st.scatter_chart(specimens, x="specimen_id", y="positive_fraction", color="group")
            else:
                st.caption("Select one compatibility cohort and marker to show the chart.")
            st.dataframe(specimens, hide_index=True)
        _download_csv("Download specimen CSV", specimens, "batch-specimens.csv")
    report = {
        "schema_version": SCHEMA_VERSION,
        "scope": "Descriptive 2D native-plane measurements",
        "aggregation_rules": AGGREGATION_RULES,
        "filters": filters,
        "selected_totals": selected,
        "import_status_totals": status_counts,
        "runs": batch.runs,
        "specimen_summaries": json.loads(specimens.to_json(orient="records")),
    }
    st.download_button(
        "Download summary report", json.dumps(report, indent=2, allow_nan=False),
        "batch-report.json", "application/json",
    )


def _download_csv(label, table, filename):
    st.download_button(label, table.to_csv(index=False), filename, "text/csv")
