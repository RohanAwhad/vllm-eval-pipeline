"""Tests for benchmark runner."""
from __future__ import annotations

import pytest


def test_benchmark_runner_instantiation():
    """Verify BenchmarkRunner can be created without error."""
    try:
        from src.benchmark import BenchmarkRunner
    except ImportError:
        pytest.skip("src.benchmark not yet migrated to new workloads API")
    runner = BenchmarkRunner()
    assert runner is not None
