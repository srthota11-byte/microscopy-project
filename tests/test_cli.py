from typer.testing import CliRunner

from microscopy_benchmark.cli import app


def test_cli_help_describes_project() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "2D fluorescence nuclei segmentation benchmark" in result.stdout
