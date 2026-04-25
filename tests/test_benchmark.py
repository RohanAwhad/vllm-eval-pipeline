"""Tests for benchmark runner."""
from __future__ import annotations

import pytest

from src.benchmark import BenchmarkRunner
from src.workloads import (
    LatencyWorkload,
    LongContextWorkload,
    MixedWorkload,
    ThroughputWorkload,
)


def test_benchmark_runner_create_throughput_workload():
    """Test BenchmarkRunner creates ThroughputWorkload correctly."""
    runner = BenchmarkRunner()
    workload = runner._create_workload("throughput")

    assert isinstance(workload, ThroughputWorkload)
    assert workload.name == "throughput"
    assert workload.concurrency == 64  # default


def test_benchmark_runner_create_throughput_workload_custom_concurrency():
    """Test BenchmarkRunner creates ThroughputWorkload with custom concurrency."""
    runner = BenchmarkRunner(concurrency=32)
    workload = runner._create_workload("throughput")

    assert isinstance(workload, ThroughputWorkload)
    assert workload.concurrency == 32


def test_benchmark_runner_create_latency_workload():
    """Test BenchmarkRunner creates LatencyWorkload correctly."""
    runner = BenchmarkRunner()
    workload = runner._create_workload("latency")

    assert isinstance(workload, LatencyWorkload)
    assert workload.name == "latency"
    assert workload.concurrency == 1  # default


def test_benchmark_runner_create_latency_workload_custom_concurrency():
    """Test BenchmarkRunner creates LatencyWorkload with custom concurrency."""
    runner = BenchmarkRunner(concurrency=4)
    workload = runner._create_workload("latency")

    assert isinstance(workload, LatencyWorkload)
    assert workload.concurrency == 4


def test_benchmark_runner_create_mixed_workload():
    """Test BenchmarkRunner creates MixedWorkload correctly."""
    runner = BenchmarkRunner()
    workload = runner._create_workload("mixed")

    assert isinstance(workload, MixedWorkload)
    assert workload.name == "mixed"
    assert workload.request_rate == 10  # default


def test_benchmark_runner_create_mixed_workload_custom_rate():
    """Test BenchmarkRunner creates MixedWorkload with custom request rate."""
    runner = BenchmarkRunner(request_rate=20)
    workload = runner._create_workload("mixed")

    assert isinstance(workload, MixedWorkload)
    assert workload.request_rate == 20


def test_benchmark_runner_create_long_context_workload():
    """Test BenchmarkRunner creates LongContextWorkload correctly."""
    runner = BenchmarkRunner()
    workload = runner._create_workload("long-context")

    assert isinstance(workload, LongContextWorkload)
    assert workload.name == "long-context"
    assert workload.concurrency == 2  # default


def test_benchmark_runner_create_long_context_workload_custom_concurrency():
    """Test BenchmarkRunner creates LongContextWorkload with custom concurrency."""
    runner = BenchmarkRunner(concurrency=4)
    workload = runner._create_workload("long-context")

    assert isinstance(workload, LongContextWorkload)
    assert workload.concurrency == 4


def test_benchmark_runner_create_unknown_workload():
    """Test BenchmarkRunner raises ValueError for unknown workload."""
    runner = BenchmarkRunner()

    with pytest.raises(ValueError, match="Unknown workload"):
        runner._create_workload("unknown-workload")


def test_benchmark_runner_with_both_parameters():
    """Test BenchmarkRunner with both concurrency and request_rate."""
    runner = BenchmarkRunner(concurrency=16, request_rate=30)

    # Verify throughput uses concurrency
    throughput = runner._create_workload("throughput")
    assert throughput.concurrency == 16

    # Verify mixed uses request_rate
    mixed = runner._create_workload("mixed")
    assert mixed.request_rate == 30

    # Verify latency uses concurrency
    latency = runner._create_workload("latency")
    assert latency.concurrency == 16
