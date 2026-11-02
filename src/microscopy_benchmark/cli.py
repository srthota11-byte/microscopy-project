"""Command-line entry point for reproducible benchmark workflows."""

from __future__ import annotations

import typer

app = typer.Typer(
    help="2D fluorescence nuclei segmentation benchmark.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Run reproducible nuclei-segmentation workflows."""
