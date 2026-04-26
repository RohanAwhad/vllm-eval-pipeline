"""Tests for Claude CLI runner."""
from __future__ import annotations

import json
from unittest.mock import patch, MagicMock
import subprocess

import pytest

from src.claude_runner import _parse_json_output, run_claude, run_claude_with_retry


def test_parse_json_output_clean():
    raw = '{"key": "value"}'
    assert _parse_json_output(raw) == {"key": "value"}


def test_parse_json_output_with_code_fence():
    raw = '```json\n{"key": "value"}\n```'
    assert _parse_json_output(raw) == {"key": "value"}


def test_parse_json_output_with_surrounding_text():
    raw = 'Here is the result:\n{"key": "value"}\nDone.'
    assert _parse_json_output(raw) == {"key": "value"}


def test_parse_json_output_invalid():
    with pytest.raises(ValueError, match="Could not parse"):
        _parse_json_output("not json at all")


def test_parse_json_output_nested():
    data = {"a": {"b": [1, 2, 3]}, "c": "d"}
    raw = f"Some text before\n{json.dumps(data)}\nSome text after"
    assert _parse_json_output(raw) == data


@patch("src.claude_runner.subprocess.run")
def test_run_claude_success(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout='{"result": "ok"}',
        stderr="",
    )
    result = run_claude("test prompt")
    assert result == {"result": "ok"}

    args = mock_run.call_args
    cmd = args[0][0]
    assert cmd[0] == "claude"
    assert "--dangerously-skip-permissions" in cmd
    assert "--effort" in cmd
    assert "-p" in cmd


@patch("src.claude_runner.subprocess.run")
def test_run_claude_nonzero_exit(mock_run):
    mock_run.return_value = MagicMock(
        returncode=1,
        stdout="",
        stderr="error happened",
    )
    with pytest.raises(RuntimeError, match="exited with code 1"):
        run_claude("test prompt")


@patch("src.claude_runner.subprocess.run")
def test_run_claude_timeout(mock_run):
    mock_run.side_effect = subprocess.TimeoutExpired(cmd="claude", timeout=60)
    with pytest.raises(subprocess.TimeoutExpired):
        run_claude("test prompt", timeout=60)


@patch("src.claude_runner.subprocess.run")
def test_run_claude_custom_model(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout='{"ok": true}',
        stderr="",
    )
    run_claude("prompt", model="sonnet-4-6")
    cmd = mock_run.call_args[0][0]
    model_idx = cmd.index("--model")
    assert cmd[model_idx + 1] == "sonnet-4-6"


@patch("src.claude_runner.run_claude")
def test_run_claude_with_retry_success_first_try(mock_run):
    mock_run.return_value = {"ok": True}
    result = run_claude_with_retry("prompt")
    assert result == {"ok": True}
    assert mock_run.call_count == 1


@patch("src.claude_runner.run_claude")
def test_run_claude_with_retry_recovers(mock_run):
    mock_run.side_effect = [
        ValueError("bad json"),
        {"ok": True},
    ]
    result = run_claude_with_retry("prompt", max_retries=1)
    assert result == {"ok": True}
    assert mock_run.call_count == 2


@patch("src.claude_runner.run_claude")
def test_run_claude_with_retry_exhausted(mock_run):
    mock_run.side_effect = ValueError("bad json")
    with pytest.raises(ValueError, match="bad json"):
        run_claude_with_retry("prompt", max_retries=1)
    assert mock_run.call_count == 2
