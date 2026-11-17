"""Local registry view within the Batch Analytics workspace."""

import json
import sqlite3

import pandas as pd
import streamlit as st

from microscopy_benchmark.batch_analytics import AGGREGATION_RULES, summarize_specimens
from microscopy_benchmark.experiment_registry import (
    import_batch,
    open_registry,
    query_images,
    query_objects,
)
from microscopy_benchmark.multichannel_ui import local_path


def render_registry(batch):
    st.caption("Store validated Batch Analytics imports in a local SQLite file.")
    path = st.text_input(
        "Experiment database", value="data/registry/experiments.sqlite3", key="registry_path",
    )
    if st.button("Create or open database", key="registry_open"):
        st.session_state.pop("registry_active_path", None)
        try:
            if not path.strip():
                raise ValueError("Enter a database filename.")
            active = local_path(path)
            with open_registry(active):
                pass
            st.session_state["registry_active_path"] = active
        except (OSError, ValueError, sqlite3.Error) as error:
            st.error(f"Could not open experiment database. {error}")
    active = st.session_state.get("registry_active_path")
    if active is None:
        return
    if not active.is_file():
        st.error("The open database file moved or was removed. Choose a database again.")
        return
    st.caption(f"Open database — {active.name}")
    try:
        with open_registry(active) as db:
            if st.button(
                "Save current import to registry", key="registry_import", disabled=batch is None
            ):
                counts = import_batch(db, batch)
                message = ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
                st.info(f"Import recorded. {message}")
            _browse(db)
    except (OSError, ValueError, sqlite3.Error) as error:
        st.error(f"Experiment registry operation failed. {error}")


def _browse(db):
    runs = pd.read_sql_query(
        "SELECT run_id, export_name, analysis_date, config_id, export_status "
        "FROM analysis_runs ORDER BY analysis_date DESC, rowid DESC",
        db,
    )
    measurements = query_images(db)
    history, inventory, results = st.tabs(
        ["Import history", "Specimens and acquisitions", "Analyses"]
    )
    with history:
        st.dataframe(pd.read_sql_query(
            "SELECT h.import_id, h.imported_at, o.export_name, o.export_item, o.status, o.message "
            "FROM import_history h JOIN import_outcomes o USING(import_id) "
            "ORDER BY h.import_id DESC, o.outcome_id",
            db,
        ), hide_index=True)
    with inventory:
        st.caption("Specimens")
        st.dataframe(pd.read_sql_query(
            'SELECT s.specimen_id, s.animal_id, a.group_name AS "group" '
            "FROM specimens s JOIN animals a USING(animal_id) ORDER BY s.specimen_id",
            db,
        ), hide_index=True)
        st.caption("Acquisitions")
        st.dataframe(pd.read_sql_query(
            "SELECT source_sha256, specimen_id, region, staining_batch FROM acquisitions "
            "ORDER BY source_sha256",
            db,
        ), hide_index=True)
    with results:
        if runs.empty:
            st.info("Import a completed analysis to browse measurements.")
            return
        labels = {
            row.run_id: f"{row.export_name} · {row.analysis_date or 'date unavailable'} "
                        f"· {row.run_id[:8]}"
            for row in runs.itertuples()
        }
        run_id = st.selectbox(
            "Historical analysis", [None, *labels],
            format_func=lambda value: labels[value] if value else "All analyses",
            key="registry_run",
        )
        filters = {"run_id": run_id}
        for column, label in (
            ("marker", "Marker"), ("animal_id", "Animal"), ("group", "Experimental group"),
            ("region", "Brain region"), ("analysis_date", "Analysis date"),
            ("cohort_id", "Compatibility cohort"),
        ):
            options = sorted(measurements[column].dropna().unique())
            filters[column] = st.selectbox(label, [None, *options], key=f"registry_{column}")
        images = query_images(db, **filters)
        if run_id is not None:
            _show_configuration(db, run_id)
        st.caption("Image–marker rows. Empty analysis dates were not recorded by the exporter.")
        st.dataframe(images, hide_index=True)
        _download("Download registry image CSV", images, "registry-images.csv")
        _download(
            "Download registry object CSV", query_objects(db, **filters), "registry-objects.csv"
        )
        specimens = summarize_specimens(images)
        if not specimens.empty:
            st.caption(AGGREGATION_RULES)
            st.dataframe(specimens, hide_index=True)
            if specimens["cohort_id"].nunique() == specimens["marker"].nunique() == 1:
                st.scatter_chart(specimens, x="specimen_id", y="positive_fraction", color="group")
            else:
                st.caption("Select one marker and compatibility cohort for the comparison chart.")


def _show_configuration(db, run_id):
    settings, panel, versions = db.execute(
        "SELECT c.settings_json, c.panel_json, c.versions_json FROM analysis_runs r "
        "JOIN analysis_configurations c USING(config_id) WHERE r.run_id = ?", (run_id,)
    ).fetchone()
    with st.expander("Recorded analysis settings"):
        st.json({"settings": json.loads(settings), "panel": json.loads(panel),
                 "software_versions": json.loads(versions)})


def _download(label, data, filename):
    st.download_button(label, data.to_csv(index=False), filename, "text/csv")
