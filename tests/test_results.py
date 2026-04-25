"""Tests for result models and storage."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from src.config import ServerConfig
from src.results import BenchmarkMetrics, BenchmarkResult, ResultStore


def test_benchmark_metrics_creation():
    """Test BenchmarkMetrics can be created with various fields."""
    metrics = BenchmarkMetrics(
        throughput_tps=1000.5,
        latency_p50_ms=10.2,
        latency_p95_ms=25.8,
        latency_p99_ms=45.3,
        gpu_cache_usage_avg=75.5,
    )

    assert metrics.throughput_tps == 1000.5
    assert metrics.latency_p50_ms == 10.2
    assert metrics.latency_p95_ms == 25.8
    assert metrics.latency_p99_ms == 45.3
    assert metrics.gpu_cache_usage_avg == 75.5


def test_benchmark_metrics_optional_fields():
    """Test BenchmarkMetrics with optional fields as None."""
    metrics = BenchmarkMetrics()

    assert metrics.throughput_tps is None
    assert metrics.latency_p50_ms is None
    assert metrics.latency_p95_ms is None


def test_benchmark_result_creation():
    """Test BenchmarkResult creation with defaults."""
    config = ServerConfig()
    metrics = BenchmarkMetrics(throughput_tps=1000.0)

    result = BenchmarkResult(
        model="test-model",
        config=config,
        workload="throughput",
        metrics=metrics,
        duration_seconds=300.5,
    )

    assert result.model == "test-model"
    assert result.workload == "throughput"
    assert result.duration_seconds == 300.5
    assert result.metrics.throughput_tps == 1000.0
    assert isinstance(result.run_id, type(uuid4()))
    assert isinstance(result.timestamp, datetime)


def test_benchmark_result_json_serialization():
    """Test BenchmarkResult can be serialized to JSON."""
    config = ServerConfig(tensor_parallel_size=2)
    metrics = BenchmarkMetrics(throughput_tps=1000.0)

    result = BenchmarkResult(
        model="test-model",
        config=config,
        workload="throughput",
        metrics=metrics,
        duration_seconds=300.5,
    )

    # Serialize to JSON
    json_str = result.model_dump_json()
    data = json.loads(json_str)

    assert data["model"] == "test-model"
    assert data["workload"] == "throughput"
    assert data["config"]["tensor_parallel_size"] == 2
    assert data["metrics"]["throughput_tps"] == 1000.0


def test_result_store_save():
    """Test ResultStore can save results to JSON files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ResultStore(tmpdir)

        config = ServerConfig()
        metrics = BenchmarkMetrics(throughput_tps=1000.0)
        result = BenchmarkResult(
            model="test-model",
            config=config,
            workload="throughput",
            metrics=metrics,
            duration_seconds=300.5,
        )

        # Save result
        filepath = store.save(result)

        # Check file exists
        assert filepath.exists()
        assert filepath.suffix == ".json"

        # Check directory structure
        assert "throughput" in str(filepath)


def test_result_store_load():
    """Test ResultStore can load results from JSON files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ResultStore(tmpdir)

        # Create and save result
        config = ServerConfig(tensor_parallel_size=4)
        metrics = BenchmarkMetrics(throughput_tps=1000.0, latency_p95_ms=25.5)
        result = BenchmarkResult(
            model="test-model",
            config=config,
            workload="latency",
            metrics=metrics,
            duration_seconds=300.5,
        )

        filepath = store.save(result)

        # Load result
        loaded = store.load(filepath)

        assert loaded.model == result.model
        assert loaded.workload == result.workload
        assert loaded.config.tensor_parallel_size == 4
        assert loaded.metrics.throughput_tps == 1000.0
        assert loaded.metrics.latency_p95_ms == 25.5


def test_result_store_save_load_roundtrip():
    """Test save/load round-trip preserves data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ResultStore(tmpdir)

        config = ServerConfig(
            tensor_parallel_size=2,
            max_num_seqs=64,
            gpu_memory_utilization=0.85,
            enforce_eager=True,
        )
        metrics = BenchmarkMetrics(
            throughput_tps=1234.56,
            latency_p50_ms=12.3,
            latency_p95_ms=45.6,
            latency_p99_ms=78.9,
            gpu_cache_usage_avg=82.5,
        )
        result = BenchmarkResult(
            model="my-model",
            config=config,
            workload="mixed",
            metrics=metrics,
            duration_seconds=600.0,
        )

        # Save and load
        filepath = store.save(result)
        loaded = store.load(filepath)

        # Verify all fields match
        assert loaded.model == result.model
        assert loaded.workload == result.workload
        assert loaded.duration_seconds == result.duration_seconds
        assert loaded.config.tensor_parallel_size == result.config.tensor_parallel_size
        assert loaded.config.max_num_seqs == result.config.max_num_seqs
        assert loaded.config.enforce_eager == result.config.enforce_eager
        assert loaded.metrics.throughput_tps == result.metrics.throughput_tps
        assert loaded.metrics.latency_p95_ms == result.metrics.latency_p95_ms


def test_result_store_list_results():
    """Test ResultStore can list all results in a directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ResultStore(tmpdir)

        # Create multiple results
        config = ServerConfig()
        for i in range(3):
            metrics = BenchmarkMetrics(throughput_tps=1000.0 + i)
            result = BenchmarkResult(
                model=f"model-{i}",
                config=config,
                workload="throughput",
                metrics=metrics,
                duration_seconds=300.0,
            )
            store.save(result)

        # List results
        results = store.list_results(tmpdir)

        assert len(results) == 3
        models = {r.model for r in results}
        assert models == {"model-0", "model-1", "model-2"}


def test_result_store_list_results_empty_directory():
    """Test ResultStore returns empty list for non-existent directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ResultStore(tmpdir)
        nonexistent = Path(tmpdir) / "nonexistent"

        results = store.list_results(nonexistent)
        assert results == []
