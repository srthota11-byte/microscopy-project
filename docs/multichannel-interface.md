# Local multichannel inspector

From the project worktree in WSL:

```bash
source "$HOME/.local/bin/env"
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false
```

Open http://localhost:8501 on the same PC. The app binds to localhost; this is
not a remotely deployed service. Disabling file watching avoids repeated scans
of the Windows-backed virtual environment; restart the server after code edits.

1. Choose **Multichannel confocal**. To suggest ND2 paths, set
   `LABLENS_DATA_DIR` to your data folder before launch. Paste paths, one per line, and click Open
   files. Windows paths are translated to WSL `/mnt/<drive>/...` paths when needed.
2. Choose the active file and series/scene, Z, time or position as available.
   Indices start at zero. Native source calibration is displayed; unknown spacing
   stays unknown.
3. Expand **Marker panel & analysis settings**. Assign channel indices, marker
   names and analysis roles; adjust thresholds, background, minimum areas,
   analysis/background rectangles and optional compartment marker. Panel presets
   are starting points, not validated assays. Changing presets resets assignments.
4. Save the panel JSON for reuse, or load a saved JSON. The lab preset is
   provisionally DAPI/Iba1/CD68/MC1 in channels 0/1/2/3. Check mapping confirmation
   only after mentor confirmation. That does not validate the detection algorithm.
5. Browse native planes. Display percentile controls affect previews only.
   Maximum projection requires its own button and is display-only; analysis
   always uses the selected native Z plane.
6. Click **Analyze selected plane**. Review image summaries, magenta detection
   boundaries, object tables and spatial associations. File/plane/panel/settings
   changes mark stored results stale and hide their downloads until reanalysis.
7. Export a fresh local run and download its derived-result ZIP, or batch export
   all opened files using a fixed-index or per-file middle-plane policy. Check
   the run's `status.json` for complete, partial or failed file results.

Selected-plane analysis reads and hashes a temporary local copy, which requires
free disk space for one source file during analysis. Use a self-contained
OME-TIFF for analysis. Exports reuse the saved
result and its original checksum. If the source bytes change or the file becomes
unavailable, analyze the source again before exporting.

Nuclei use classical watershed by default. To use StarDist, launch with
`uv run --locked --extra stardist microscopy-benchmark app`. Select it and
explicitly click Load/download before analysis. No model download occurs during
ordinary file opening or baseline analysis. Benchmark and legacy inspector modes
remain available in the source selector.

All prototype outputs are `experimental_unvalidated`. Signal regions are not
necessarily individual cells; puncta may merge; selected-plane overlap does not
establish uptake or 3D colocalization. Originals are never modified or included
in the result ZIP. The [synthetic CPU demo](../README.md#run-the-cpu-demo)
shows the workflow. Mentor review and full assay validation remain open.
