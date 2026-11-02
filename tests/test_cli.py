from typer.testing import CliRunner

from microscopy_benchmark.cli import app


def test_cli_help_describes_project() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "2D fluorescence nuclei segmentation benchmark" in result.stdout


def test_prepare_bbbc039_command_is_discoverable() -> None:
    result = CliRunner().invoke(app, ["prepare-bbbc039", "--help"])

    assert result.exit_code == 0
    assert "accept-observed-hashes" in result.stdout
    assert "data_sources.toml" in result.stdout


def test_verify_environment_command_is_discoverable() -> None:
    result = CliRunner().invoke(app, ["verify-environment", "--help"])

    assert result.exit_code == 0
    assert "--mode" in result.stdout
    assert "--output" in result.stdout
