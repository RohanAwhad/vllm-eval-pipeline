"""Tests for CLI module."""
from __future__ import annotations

from typer.testing import CliRunner

from src.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    """Test that CLI help command works."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "vLLM Benchmark Pipeline CLI" in result.stdout


def test_run_command_help() -> None:
    """Test that run command help works."""
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "Run a benchmark" in result.stdout
    assert "--model" in result.stdout
    assert "--workload" in result.stdout
    assert "--duration" in result.stdout


def test_sweep_command_help() -> None:
    """Test that sweep command help works."""
    result = runner.invoke(app, ["sweep", "--help"])
    assert result.exit_code == 0
    assert "Run a parameter sweep" in result.stdout
    assert "--config" in result.stdout
    assert "--dry-run" in result.stdout
    assert "--resume" in result.stdout


def test_analyze_command_help() -> None:
    """Test that analyze command help works."""
    result = runner.invoke(app, ["analyze", "--help"])
    assert result.exit_code == 0
    assert "Analyze benchmark results" in result.stdout
    assert "--results-dir" in result.stdout
    assert "--objective" in result.stdout
    assert "--top-n" in result.stdout


def test_dashboard_command_help() -> None:
    """Test that dashboard command help works."""
    result = runner.invoke(app, ["dashboard", "--help"])
    assert result.exit_code == 0
    assert "Generate a Grafana dashboard" in result.stdout
    assert "--output" in result.stdout
    assert "--datasource" in result.stdout


def test_run_command_missing_required_args() -> None:
    """Test that run command fails without required arguments."""
    result = runner.invoke(app, ["run"])
    assert result.exit_code != 0
    # Should fail because --model is required


def test_sweep_command_missing_required_args() -> None:
    """Test that sweep command fails without required arguments."""
    result = runner.invoke(app, ["sweep"])
    assert result.exit_code != 0
    # Should fail because --config is required


def test_analyze_command_missing_required_args() -> None:
    """Test that analyze command fails without required arguments."""
    result = runner.invoke(app, ["analyze"])
    assert result.exit_code != 0
    # Should fail because --results-dir is required
