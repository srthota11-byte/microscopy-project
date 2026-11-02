"""Command-line entry point for reproducible benchmark workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from microscopy_benchmark.data import prepare_bbbc039
from microscopy_benchmark.overlap import audit_overlap
from microscopy_benchmark.provenance import capture_environment, write_json_atomic

app = typer.Typer(
    help="2D fluorescence nuclei segmentation benchmark.",
    no_args_is_help=True,
)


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
