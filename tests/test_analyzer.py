"""Tests for result analysis module."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import UUID

import pytest

from src.analyzer import ResultAnalyzer
from src.config import ServerConfig
from src.results import BenchmarkMetrics, BenchmarkResult


@pytest.fixture
def sample_results() -> list[BenchmarkResult]:
    """Create sample benchmark results for testing."""
    results = [
        BenchmarkResult(
            run_id=UUID("00000000-0000-0000-0000-000000000001"),
            timestamp=datetime(2024, 1, 1, 12, 0, 0),
            model="test-model",
            config=ServerConfig(
                tensor_parallel_size=1,
                max_num_seqs=64,
                gpu_memory_utilization=0.85,
            ),
            workload="throughput",
            metrics=BenchmarkMetrics(
                throughput_tps=100.0,
                latency_p95_ms=200.0,
                gpu_cache_usage_avg=70.0,
            ),
            duration_seconds=60.0,
        ),
        BenchmarkResult(
            run_id=UUID("00000000-0000-0000-0000-000000000002"),
            timestamp=datetime(2024, 1, 1, 12, 5, 0),
            model="test-model",
            config=ServerConfig(
                tensor_parallel_size=2,
                max_num_seqs=128,
                gpu_memory_utilization=0.90,
            ),
            workload="throughput",
            metrics=BenchmarkMetrics(
                throughput_tps=180.0,
                latency_p95_ms=150.0,
                gpu_cache_usage_avg=80.0,
            ),
            duration_seconds=60.0,
        ),
        BenchmarkResult(
            run_id=UUID("00000000-0000-0000-0000-000000000003"),
            timestamp=datetime(2024, 1, 1, 12, 10, 0),
            model="test-model",
            config=ServerConfig(
                tensor_parallel_size=4,
                max_num_seqs=128,
                gpu_memory_utilization=0.90,
            ),
            workload="latency",
            metrics=BenchmarkMetrics(
                throughput_tps=150.0,
                latency_p95_ms=100.0,
                gpu_cache_usage_avg=75.0,
            ),
            duration_seconds=60.0,
        ),
        BenchmarkResult(
            run_id=UUID("00000000-0000-0000-0000-000000000004"),
            timestamp=datetime(2024, 1, 1, 12, 15, 0),
            model="test-model",
            config=ServerConfig(
                tensor_parallel_size=2,
                max_num_seqs=64,
                gpu_memory_utilization=0.85,
            ),
            workload="throughput",
            metrics=BenchmarkMetrics(
                throughput_tps=120.0,
                latency_p95_ms=300.0,
                gpu_cache_usage_avg=65.0,
            ),
            duration_seconds=60.0,
        ),
    ]
    return results


def test_analyzer_initialization(sample_results: list[BenchmarkResult]) -> None:
    """Test ResultAnalyzer initialization."""
    analyzer = ResultAnalyzer(sample_results)
    assert analyzer.results == sample_results
    assert len(analyzer.results) == 4


def test_from_directory_all_results(tmp_path: Path, sample_results: list[BenchmarkResult]) -> None:
    """Test loading results from directory without workload filter."""
    # Create result files
    for result in sample_results:
        result_dir = tmp_path / "2024-01-01" / result.workload
        result_dir.mkdir(parents=True, exist_ok=True)
        result_file = result_dir / f"{result.run_id}.json"
        with open(result_file, "w") as f:
            f.write(result.model_dump_json(indent=2))

    # Load results
    analyzer = ResultAnalyzer.from_directory(tmp_path)
    assert len(analyzer.results) == 4


def test_from_directory_with_workload_filter(
    tmp_path: Path, sample_results: list[BenchmarkResult]
) -> None:
    """Test loading results from directory with workload filter."""
    # Create result files
    for result in sample_results:
        result_dir = tmp_path / "2024-01-01" / result.workload
        result_dir.mkdir(parents=True, exist_ok=True)
        result_file = result_dir / f"{result.run_id}.json"
        with open(result_file, "w") as f:
            f.write(result.model_dump_json(indent=2))

    # Load only throughput results
    analyzer = ResultAnalyzer.from_directory(tmp_path, workload="throughput")
    assert len(analyzer.results) == 3
    assert all(r.workload == "throughput" for r in analyzer.results)


def test_from_directory_empty(tmp_path: Path) -> None:
    """Test loading from empty directory."""
    analyzer = ResultAnalyzer.from_directory(tmp_path)
    assert len(analyzer.results) == 0


def test_find_optimal_max_throughput(sample_results: list[BenchmarkResult]) -> None:
    """Test finding optimal config by max throughput."""
    analyzer = ResultAnalyzer(sample_results)
    optimal = analyzer.find_optimal("max_throughput")

    # Should be sorted by throughput descending
    assert len(optimal) == 4
    assert optimal[0].metrics.throughput_tps == 180.0
    assert optimal[1].metrics.throughput_tps == 150.0
    assert optimal[2].metrics.throughput_tps == 120.0
    assert optimal[3].metrics.throughput_tps == 100.0


def test_find_optimal_min_latency(sample_results: list[BenchmarkResult]) -> None:
    """Test finding optimal config by min latency."""
    analyzer = ResultAnalyzer(sample_results)
    optimal = analyzer.find_optimal("min_latency")

    # Should be sorted by latency ascending
    assert len(optimal) == 4
    assert optimal[0].metrics.latency_p95_ms == 100.0
    assert optimal[1].metrics.latency_p95_ms == 150.0
    assert optimal[2].metrics.latency_p95_ms == 200.0
    assert optimal[3].metrics.latency_p95_ms == 300.0


def test_find_optimal_balanced(sample_results: list[BenchmarkResult]) -> None:
    """Test finding optimal config with balanced objective."""
    analyzer = ResultAnalyzer(sample_results)
    optimal = analyzer.find_optimal("balanced")

    # Should be sorted by throughput/latency ratio descending
    assert len(optimal) == 4
    # Result 3: 150/100 = 1.5 (best ratio)
    assert optimal[0].run_id == UUID("00000000-0000-0000-0000-000000000003")
    # Result 2: 180/150 = 1.2
    assert optimal[1].run_id == UUID("00000000-0000-0000-0000-000000000002")


def test_find_optimal_invalid_objective(sample_results: list[BenchmarkResult]) -> None:
    """Test find_optimal with invalid objective raises ValueError."""
    analyzer = ResultAnalyzer(sample_results)
    with pytest.raises(ValueError, match="Unknown objective"):
        analyzer.find_optimal("invalid_objective")


def test_comparison_table(sample_results: list[BenchmarkResult]) -> None:
    """Test comparison table generation."""
    analyzer = ResultAnalyzer(sample_results)
    table = analyzer.comparison_table(top_n=2)

    assert len(table) == 2
    # Top result should have highest throughput
    assert table[0]["rank"] == 1
    assert table[0]["throughput_tps"] == 180.0
    assert table[0]["tp_size"] == 2
    assert table[0]["max_num_seqs"] == 128

    assert table[1]["rank"] == 2
    assert table[1]["throughput_tps"] == 150.0


def test_comparison_table_structure(sample_results: list[BenchmarkResult]) -> None:
    """Test comparison table has correct structure."""
    analyzer = ResultAnalyzer(sample_results)
    table = analyzer.comparison_table(top_n=1)

    assert len(table) == 1
    row = table[0]

    # Check all required keys are present
    assert "rank" in row
    assert "tp_size" in row
    assert "max_num_seqs" in row
    assert "gpu_mem_util" in row
    assert "throughput_tps" in row
    assert "latency_p95_ms" in row
    assert "gpu_cache_usage" in row


def test_pareto_frontier(sample_results: list[BenchmarkResult]) -> None:
    """Test Pareto frontier identification."""
    analyzer = ResultAnalyzer(sample_results)
    pareto = analyzer.pareto_frontier()

    # Result 2 (180 tps, 150ms) and Result 3 (150 tps, 100ms) should be Pareto-optimal
    # Result 2 is not dominated (highest throughput)
    # Result 3 is not dominated (lowest latency)
    # Result 1 (100 tps, 200ms) is dominated by both
    # Result 4 (120 tps, 300ms) is dominated by both

    pareto_ids = {r.run_id for r in pareto}
    assert UUID("00000000-0000-0000-0000-000000000002") in pareto_ids  # 180 tps, 150ms
    assert UUID("00000000-0000-0000-0000-000000000003") in pareto_ids  # 150 tps, 100ms


def test_pareto_frontier_sorted(sample_results: list[BenchmarkResult]) -> None:
    """Test Pareto frontier is sorted by throughput descending."""
    analyzer = ResultAnalyzer(sample_results)
    pareto = analyzer.pareto_frontier()

    # Should be sorted by throughput descending
    throughputs = [r.metrics.throughput_tps for r in pareto]
    assert throughputs == sorted(throughputs, reverse=True)


def test_aggregate_by_parameter_tensor_parallel_size(
    sample_results: list[BenchmarkResult],
) -> None:
    """Test aggregating results by tensor_parallel_size."""
    analyzer = ResultAnalyzer(sample_results)
    aggregated = analyzer.aggregate_by_parameter("tensor_parallel_size")

    # Should have groups for TP sizes 1, 2, 4
    assert "1" in aggregated
    assert "2" in aggregated
    assert "4" in aggregated

    # TP size 1: 1 result
    assert aggregated["1"]["count"] == 1
    assert aggregated["1"]["avg_throughput"] == 100.0

    # TP size 2: 2 results (180 + 120) / 2 = 150
    assert aggregated["2"]["count"] == 2
    assert aggregated["2"]["avg_throughput"] == 150.0

    # TP size 4: 1 result
    assert aggregated["4"]["count"] == 1
    assert aggregated["4"]["avg_throughput"] == 150.0


def test_aggregate_by_parameter_structure(sample_results: list[BenchmarkResult]) -> None:
    """Test aggregate_by_parameter returns correct structure."""
    analyzer = ResultAnalyzer(sample_results)
    aggregated = analyzer.aggregate_by_parameter("max_num_seqs")

    for param_value, metrics in aggregated.items():
        assert "count" in metrics
        assert "avg_throughput" in metrics
        assert "avg_latency_p95" in metrics
        assert "avg_gpu_cache_usage" in metrics


def test_aggregate_by_parameter_invalid(sample_results: list[BenchmarkResult]) -> None:
    """Test aggregate_by_parameter with invalid parameter raises AttributeError."""
    analyzer = ResultAnalyzer(sample_results)
    with pytest.raises(AttributeError):
        analyzer.aggregate_by_parameter("invalid_param")


def test_aggregate_by_parameter_empty_results() -> None:
    """Test aggregate_by_parameter with empty results."""
    analyzer = ResultAnalyzer([])
    aggregated = analyzer.aggregate_by_parameter("tensor_parallel_size")
    assert aggregated == {}


def test_find_optimal_with_none_metrics() -> None:
    """Test find_optimal handles results with None metrics correctly."""
    results = [
        BenchmarkResult(
            run_id=UUID("00000000-0000-0000-0000-000000000001"),
            timestamp=datetime(2024, 1, 1, 12, 0, 0),
            model="test-model",
            config=ServerConfig(),
            workload="throughput",
            metrics=BenchmarkMetrics(
                throughput_tps=100.0,
                latency_p95_ms=None,  # Missing metric
            ),
            duration_seconds=60.0,
        ),
        BenchmarkResult(
            run_id=UUID("00000000-0000-0000-0000-000000000002"),
            timestamp=datetime(2024, 1, 1, 12, 5, 0),
            model="test-model",
            config=ServerConfig(),
            workload="throughput",
            metrics=BenchmarkMetrics(
                throughput_tps=None,  # Missing metric
                latency_p95_ms=150.0,
            ),
            duration_seconds=60.0,
        ),
    ]

    analyzer = ResultAnalyzer(results)

    # max_throughput should only include results with throughput
    optimal_throughput = analyzer.find_optimal("max_throughput")
    assert len(optimal_throughput) == 1
    assert optimal_throughput[0].metrics.throughput_tps == 100.0

    # min_latency should only include results with latency
    optimal_latency = analyzer.find_optimal("min_latency")
    assert len(optimal_latency) == 1
    assert optimal_latency[0].metrics.latency_p95_ms == 150.0

    # balanced should filter out results without both metrics
    optimal_balanced = analyzer.find_optimal("balanced")
    assert len(optimal_balanced) == 0
