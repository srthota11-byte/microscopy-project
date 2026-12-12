import click
from typer.testing import CliRunner

from microscopy_benchmark.cli import app


def test_cli_help_describes_project() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "2D fluorescence nuclei segmentation benchmark" in result.stdout


def test_prepare_bbbc039_command_is_discoverable() -> None:
    result = CliRunner().invoke(app, ["prepare-bbbc039", "--help"])

    assert result.exit_code == 0
    output = click.unstyle(result.stdout)
    assert "accept-observed-hashes" in output
    assert "data_sources.toml" in output


def test_verify_environment_command_is_discoverable() -> None:
    result = CliRunner().invoke(app, ["verify-environment", "--help"])

    assert result.exit_code == 0
    output = click.unstyle(result.stdout)
    assert "--mode" in output
    assert "--output" in output
