"""Command-line entry point for reproducible benchmark workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from microscopy_benchmark.data import prepare_bbbc039

app = typer.Typer(
    help="2D fluorescence nuclei segmentation benchmark.",
    no_args_is_help=True,
)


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
