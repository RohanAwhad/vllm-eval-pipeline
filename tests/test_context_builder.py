"""Tests for analysis context builder."""
from __future__ import annotations

from datetime import datetime
from uuid import UUID

from src.analyzer import ResultAnalyzer
from src.config import ServerConfig
from src.context_builder import (
    AnalysisContext,
    AnomalyFlag,
    _detect_anomalies,
    _result_to_compact,
    build_analysis_context,
    build_prompt,
)
from src.results import BenchmarkMetrics, BenchmarkResult


def _make_result(
    run_id: str,
    throughput: float = 100.0,
    latency_p95: float = 200.0,
    tp_size: int = 1,
    max_num_seqs: int = 64,
    gpu_mem: float = 0.90,
    error_rate: float | None = 0.0,
    request_count: int | None = 100,
    gpu_cache: float | None = 70.0,
) -> BenchmarkResult:
    return BenchmarkResult(
        run_id=UUID(f"00000000-0000-0000-0000-{run_id:>012s}"),
        timestamp=datetime(2024, 1, 1, 12, 0, 0),
        model="test-model",
        config=ServerConfig(
            tensor_parallel_size=tp_size,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_mem,
        ),
        workload="throughput",
        metrics=BenchmarkMetrics(
            throughput_tps=throughput,
            latency_p95_ms=latency_p95,
            gpu_cache_usage_avg=gpu_cache,
            error_rate=error_rate,
            request_count=request_count,
        ),
        duration_seconds=60.0,
    )


def test_result_to_compact():
    r = _make_result("1", throughput=500.0)
    compact = _result_to_compact(r)
    assert "config" in compact
    assert "metrics" in compact
    assert "run_id" in compact
    assert compact["metrics"]["throughput_tps"] == 500.0


def test_result_to_compact_excludes_none():
    r = _make_result("1")
    r.metrics.gpu_memory_peak_gb = None
    compact = _result_to_compact(r)
    assert "gpu_memory_peak_gb" not in compact["metrics"]


def test_detect_anomalies_high_error_rate():
    r = _make_result("1", error_rate=0.25)
    flags = _detect_anomalies([r])
    assert any(f.kind == "high_error_rate" for f in flags)


def test_detect_anomalies_low_request_volume():
    r = _make_result("1", request_count=5)
    flags = _detect_anomalies([r])
    assert any(f.kind == "low_request_volume" for f in flags)


def test_detect_anomalies_cache_saturation():
    r = _make_result("1", gpu_cache=97.0)
    flags = _detect_anomalies([r])
    assert any(f.kind == "cache_saturation" for f in flags)


def test_detect_anomalies_clean():
    r = _make_result("1", error_rate=0.01, request_count=500, gpu_cache=60.0)
    flags = _detect_anomalies([r])
    assert len(flags) == 0


def test_build_analysis_context_empty():
    analyzer = ResultAnalyzer([])
    ctx = build_analysis_context(analyzer)
    assert ctx.total_runs == 0
    assert ctx.top_by_throughput == []
    assert ctx.pareto_frontier == []


def test_build_analysis_context_basic():
    results = [
        _make_result("1", throughput=100.0, latency_p95=200.0, tp_size=1),
        _make_result("2", throughput=200.0, latency_p95=150.0, tp_size=2),
        _make_result("3", throughput=150.0, latency_p95=100.0, tp_size=4),
    ]
    analyzer = ResultAnalyzer(results)
    ctx = build_analysis_context(analyzer, top_n=2)

    assert ctx.model == "test-model"
    assert ctx.workload == "throughput"
    assert ctx.total_runs == 3
    assert len(ctx.top_by_throughput) == 2
    assert len(ctx.top_by_latency) == 2
    assert len(ctx.pareto_frontier) >= 1
    assert "tensor_parallel_size" in ctx.parameter_effects


def test_build_analysis_context_with_constraints():
    results = [_make_result("1")]
    analyzer = ResultAnalyzer(results)
    ctx = build_analysis_context(
        analyzer,
        objective="min_latency",
        constraints=["latency_p95_ms<=250"],
        budget=5,
    )
    assert ctx.objective == "min_latency"
    assert ctx.constraints == ["latency_p95_ms<=250"]
    assert ctx.budget == 5


def test_build_analysis_context_with_failures():
    results = [_make_result("1")]
    analyzer = ResultAnalyzer(results)
    failed = [{"config_hash": "abc123", "config": {"tp": 8}, "error": "OOM"}]
    ctx = build_analysis_context(analyzer, failed_configs=failed)
    assert len(ctx.failed_configs) == 1


def test_build_prompt_contains_objective():
    results = [_make_result("1")]
    analyzer = ResultAnalyzer(results)
    ctx = build_analysis_context(analyzer, objective="max_throughput")
    prompt = build_prompt(ctx)
    assert "max_throughput" in prompt
    assert "JSON" in prompt


def test_build_prompt_contains_context_data():
    results = [_make_result("1", throughput=999.0)]
    analyzer = ResultAnalyzer(results)
    ctx = build_analysis_context(analyzer)
    prompt = build_prompt(ctx)
    assert "999.0" in prompt
    assert "test-model" in prompt
