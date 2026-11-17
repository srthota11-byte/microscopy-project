"""Command-line entry point for reproducible benchmark workflows."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Annotated

import typer

from microscopy_benchmark.analysis import (
    build_review_packet,
    freeze_configuration,
    run_frozen_evaluation,
    run_validation_search,
)
from microscopy_benchmark.config import BaselineConfig, StarDistConfig
from microscopy_benchmark.data import prepare_bbbc039
from microscopy_benchmark.multichannel import run_multichannel
from microscopy_benchmark.overlap import audit_overlap
from microscopy_benchmark.panels import AnalysisSettings, load_panel
from microscopy_benchmark.provenance import capture_environment, write_json_atomic
from microscopy_benchmark.volume_io import inspect_volume

app = typer.Typer(
    help="2D fluorescence nuclei segmentation benchmark.",
    no_args_is_help=True,
)


@app.command("inspect-volume")
def inspect_volume_command(path: Path, series: int = 0) -> None:
    """Read local ND2/OME-TIFF dimensions, channels and calibration."""
    payload = asdict(inspect_volume(path, series=series))
    payload["path"] = str(payload["path"])
    typer.echo(json.dumps(payload, indent=2))


@app.command("analyze-multichannel")
def analyze_multichannel_command(
    paths: list[Path],
    output: Annotated[Path, typer.Option("--output")],
    panel: Path = Path("configs/panels/lab-provisional.json"),
    settings: Path | None = None,
    plane_policy: str = "middle",
    z: int = 0,
    time: int = 0,
    position: int = 0,
    series: int = 0,
) -> None:
    """Export experimental measurements from one native plane per local file."""
    options = (
        AnalysisSettings.model_validate_json(settings.read_text("utf-8"))
        if settings
        else AnalysisSettings()
    )
    typer.echo(
        run_multichannel(
            paths,
            load_panel(panel),
            options,
            output,
            plane_policy=plane_policy,
            z=z,
            time=time,
            position=position,
            series=series,
        )
    )


@app.command("app")
def app_command(
    port: Annotated[int, typer.Option("--port")] = 8501,
) -> None:
    """Launch the local-only inspector bound to 127.0.0.1."""
    script = Path(__file__).resolve().parents[2] / "app.py"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(script),
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        check=True,
    )


@app.command("build-review-packet")
def build_review_packet_command(
    run_directory: Annotated[Path, typer.Option("--run-directory")],
    manifest: Annotated[Path, typer.Option("--manifest")],
    output: Annotated[Path, typer.Option("--output")],
    method: Annotated[str, typer.Option("--method")] = "stardist",
) -> None:
    """Export fixed review overlays and an unanswered human-review CSV."""
    typer.echo(build_review_packet(run_directory, manifest, output, method=method))


@app.command("audit-overlap")
def audit_overlap_command(
    manifest: Annotated[Path, typer.Option("--manifest")],
    bbbc038_root: Annotated[Path, typer.Option("--bbbc038-root")],
    output: Annotated[Path, typer.Option("--output")],
) -> None:
    """Audit prepared BBBC039 images against extracted BBBC038 training images."""
    try:
        report = audit_overlap(manifest, bbbc038_root, output)
    except (OSError, RuntimeError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"Overlap audit: {report}")


@app.callback()
def main() -> None:
    """Run reproducible nuclei-segmentation workflows."""


def _search_candidates(config: Path) -> tuple[dict, str]:
    settings = tomllib.loads(config.read_text("utf-8"))["search"]
    baseline = tomllib.loads(Path(settings["baseline_grid"]).read_text("utf-8"))["baseline_grid"]
    stardist = tomllib.loads(Path(settings["stardist_grid"]).read_text("utf-8"))["stardist_grid"]
    candidates = {
        "baseline": [
            BaselineConfig(
                threshold_method=method,
                min_object_size=size,
                marker_min_distance=distance,
                intensity_percentiles=baseline["intensity_percentiles"],
                local_block_size=baseline["local_block_size"],
                local_offset=baseline["local_offset"],
            )
            for method, size, distance in product(
                baseline["threshold_methods"],
                baseline["min_object_sizes"],
                baseline["marker_min_distances"],
            )
        ],
        "stardist": [
            StarDistConfig(
                percentile_low=pair[0],
                percentile_high=pair[1],
                probability_threshold=probability,
                nms_threshold=stardist["nms_threshold"],
            )
            for pair, probability in product(
                stardist["percentile_pairs"],
                stardist["probability_thresholds"],
            )
        ],
    }
    return candidates, settings["execution_mode"]


@app.command("search-validation")
def search_validation_command(
    manifest: Annotated[Path, typer.Option("--manifest")],
    output: Annotated[Path, typer.Option("--output")],
    config: Annotated[Path, typer.Option("--config")] = Path("configs/benchmark-search.toml"),
) -> None:
    """Run the predeclared validation grid and preserve every score."""
    candidates, mode = _search_candidates(config)
    typer.echo(run_validation_search(manifest, candidates, output, execution_mode=mode))


@app.command("smoke")
def smoke_command(
    manifest: Annotated[Path, typer.Option("--manifest")],
    output: Annotated[Path, typer.Option("--output")],
    config: Annotated[Path, typer.Option("--config")] = Path("configs/benchmark-search.toml"),
) -> None:
    """Run one training image through both adapters."""
    candidates, mode = _search_candidates(config)
    candidates = {method: values[:1] for method, values in candidates.items()}
    typer.echo(
        run_validation_search(manifest, candidates, output, execution_mode=mode, split="train")
    )


@app.command("freeze-config")
def freeze_config_command(
    search: Annotated[Path, typer.Option("--search")],
    output: Annotated[Path, typer.Option("--output")],
) -> None:
    """Create an immutable snapshot of validation selections and provenance."""
    payload = json.loads(search.read_text("utf-8"))
    if not payload.get("selections"):
        raise typer.BadParameter("search must contain completed validation selections")
    typer.echo(freeze_configuration(payload, output))


@app.command("evaluate-frozen-test")
def evaluate_frozen_test_command(
    frozen: Annotated[Path, typer.Option("--frozen")],
    manifest: Annotated[Path, typer.Option("--manifest")],
    inclusion: Annotated[Path, typer.Option("--inclusion")],
    output: Annotated[Path, typer.Option("--output")],
    mode: Annotated[str, typer.Option("--mode")] = "cpu",
    authorize_test: Annotated[bool, typer.Option("--authorize-test")] = False,
) -> None:
    """Evaluate frozen choices after explicit authorization to access test labels."""
    if not authorize_test:
        raise typer.BadParameter("explicit --authorize-test required after frozen-choice review")
    try:
        destination = run_frozen_evaluation(
            frozen, manifest, inclusion, output, execution_mode=mode
        )
    except (OSError, RuntimeError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    typer.echo(destination)


@app.command("prepare-bbbc039")
def prepare_bbbc039_command(
    data_directory: Annotated[Path, typer.Option("--data-directory")] = Path("data"),
    source_config: Annotated[Path, typer.Option("--source-config")] = Path(
        "configs/data_sources.toml"
    ),
    accept_observed_hashes: Annotated[bool, typer.Option("--accept-observed-hashes")] = False,
) -> None:
    """Download, validate, and prepare official BBBC039v1 artifacts."""
    try:
        manifest = prepare_bbbc039(
            data_directory,
            source_config,
            accept_observed_hashes=accept_observed_hashes,
        )
    except (OSError, RuntimeError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"Prepared manifest: {manifest}")


@app.command("verify-environment")
def verify_environment_command(
    mode: Annotated[str, typer.Option("--mode")] = "cpu",
    output: Annotated[Path, typer.Option("--output")] = Path("artifacts/environment.json"),
) -> None:
    """Verify TensorFlow devices and record reproducibility metadata."""
    if mode not in {"cpu", "gpu"}:
        typer.echo("--mode must be either 'cpu' or 'gpu'", err=True)
        raise typer.Exit(code=2)
    try:
        environment = capture_environment(mode)
        write_json_atomic(output, environment)
    except (OSError, RuntimeError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"Verified {mode.upper()} environment: {output}")
