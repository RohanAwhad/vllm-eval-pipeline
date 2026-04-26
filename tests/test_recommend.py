"""Tests for recommendation models and pipeline."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import pytest
import yaml

from src.config import ServerConfig
from src.context_builder import AnalysisContext, build_analysis_context
from src.analyzer import ResultAnalyzer
from src.recommend import (
    AnomalyReport,
    NextExperiment,
    NextSweep,
    RecommendationReport,
    RecommendedConfig,
    build_markdown_report,
    build_next_sweep_yaml,
    run_recommendation,
    validate_next_sweep,
    validate_recommended_configs,
)
from src.results import BenchmarkMetrics, BenchmarkResult


def _make_result(run_id_suffix: str, throughput: float = 100.0) -> BenchmarkResult:
    return BenchmarkResult(
        run_id=UUID(f"00000000-0000-0000-0000-{run_id_suffix:>012s}"),
        timestamp=datetime(2024, 1, 1, 12, 0, 0),
        model="test-model",
        config=ServerConfig(tensor_parallel_size=1, max_num_seqs=64),
        workload="throughput",
        metrics=BenchmarkMetrics(throughput_tps=throughput, latency_p95_ms=200.0),
        duration_seconds=60.0,
    )


def _make_report(**overrides) -> RecommendationReport:
    defaults = {
        "executive_summary": "Test summary",
        "best_configs": [
            RecommendedConfig(
                config={"tensor_parallel_size": 2, "max_num_seqs": 128, "gpu_memory_utilization": 0.9},
                why="best throughput",
                expected_benefit="higher tps",
                expected_downside="more memory",
                confidence="high",
                supporting_evidence="run 00000000",
            )
        ],
        "tradeoffs": ["higher TP = more throughput but more latency"],
        "anomalies": [],
        "recommended_next_experiments": [
            NextExperiment(
                config={"tensor_parallel_size": 4, "max_num_seqs": 256, "gpu_memory_utilization": 0.95},
                rationale="explore higher parallelism",
            )
        ],
        "next_sweep": NextSweep(
            parameters={"tensor_parallel_size": [2, 4], "max_num_seqs": [128, 256]},
            rationale="refine around top configs",
        ),
        "confidence": "medium",
        "open_questions": ["Does TP=8 work?"],
    }
    defaults.update(overrides)
    return RecommendationReport(**defaults)


def test_recommended_config_valid():
    cfg = RecommendedConfig(
        config={"tensor_parallel_size": 2},
        why="good",
        expected_benefit="fast",
        expected_downside="mem",
        confidence="high",
        supporting_evidence="run_1",
    )
    assert cfg.confidence == "high"


def test_recommended_config_invalid_confidence():
    with pytest.raises(ValueError, match="confidence"):
        RecommendedConfig(
            config={},
            why="",
            expected_benefit="",
            expected_downside="",
            confidence="maybe",
            supporting_evidence="",
        )


def test_recommendation_report_creation():
    report = _make_report()
    assert report.executive_summary == "Test summary"
    assert len(report.best_configs) == 1
    assert report.confidence == "medium"


def test_recommendation_report_invalid_confidence():
    with pytest.raises(ValueError):
        _make_report(confidence="uncertain")


def test_validate_recommended_configs_valid():
    report = _make_report()
    warnings = validate_recommended_configs(report)
    assert warnings == []


def test_validate_recommended_configs_invalid():
    report = _make_report(
        best_configs=[
            RecommendedConfig(
                config={"tensor_parallel_size": 3},
                why="bad",
                expected_benefit="",
                expected_downside="",
                confidence="low",
                supporting_evidence="",
            )
        ]
    )
    warnings = validate_recommended_configs(report)
    assert len(warnings) == 1
    assert "invalid ServerConfig" in warnings[0]


def test_validate_next_sweep_valid():
    report = _make_report()
    ctx = AnalysisContext(
        model="test-model",
        workload="throughput",
        total_runs=1,
        date_range=("2024-01-01", "2024-01-01"),
        top_by_throughput=[],
        top_by_latency=[],
        top_by_balanced=[],
        pareto_frontier=[],
        parameter_effects={},
        anomalies=[],
        failed_configs=[],
        objective="max_throughput",
        constraints=[],
        budget=10,
    )
    warnings = validate_next_sweep(report, ctx)
    assert warnings == []


def test_validate_next_sweep_invalid_params():
    report = _make_report(
        next_sweep=NextSweep(
            parameters={"tensor_parallel_size": [3, 5]},
            rationale="bad values",
        )
    )
    ctx = AnalysisContext(
        model="test-model",
        workload="throughput",
        total_runs=1,
        date_range=("2024-01-01", "2024-01-01"),
        top_by_throughput=[],
        top_by_latency=[],
        top_by_balanced=[],
        pareto_frontier=[],
        parameter_effects={},
        anomalies=[],
        failed_configs=[],
        objective="max_throughput",
        constraints=[],
        budget=10,
    )
    warnings = validate_next_sweep(report, ctx)
    assert len(warnings) == 1
    assert "invalid sweep config" in warnings[0]


def test_build_next_sweep_yaml():
    report = _make_report()
    ctx = AnalysisContext(
        model="test-model",
        workload="throughput",
        total_runs=1,
        date_range=("", ""),
        top_by_throughput=[],
        top_by_latency=[],
        top_by_balanced=[],
        pareto_frontier=[],
        parameter_effects={},
        anomalies=[],
        failed_configs=[],
        objective="max_throughput",
        constraints=[],
        budget=10,
    )
    result = build_next_sweep_yaml(report, ctx)
    assert result is not None
    assert result["model"] == "test-model"
    assert result["workload"] == "throughput"
    assert "parameters" in result


def test_build_next_sweep_yaml_none():
    report = _make_report(next_sweep=None)
    ctx = AnalysisContext(
        model="m", workload="w", total_runs=0, date_range=("", ""),
        top_by_throughput=[], top_by_latency=[], top_by_balanced=[],
        pareto_frontier=[], parameter_effects={}, anomalies=[],
        failed_configs=[], objective="max_throughput", constraints=[], budget=10,
    )
    assert build_next_sweep_yaml(report, ctx) is None


def test_build_markdown_report():
    report = _make_report()
    ctx = AnalysisContext(
        model="test-model",
        workload="throughput",
        total_runs=10,
        date_range=("2024-01-01 12:00", "2024-01-01 13:00"),
        top_by_throughput=[],
        top_by_latency=[],
        top_by_balanced=[],
        pareto_frontier=[],
        parameter_effects={},
        anomalies=[],
        failed_configs=[],
        objective="max_throughput",
        constraints=[],
        budget=10,
    )
    md = build_markdown_report(report, ctx)
    assert "# Benchmark Recommendation Report" in md
    assert "test-model" in md
    assert "Test summary" in md
    assert "Best Configurations" in md
    assert "Tradeoffs" in md
    assert "Open Questions" in md


def test_build_markdown_report_with_anomalies():
    report = _make_report(
        anomalies=[AnomalyReport(description="high error", likely_cause="OOM", severity="high")]
    )
    ctx = AnalysisContext(
        model="m", workload="w", total_runs=1, date_range=("", ""),
        top_by_throughput=[], top_by_latency=[], top_by_balanced=[],
        pareto_frontier=[], parameter_effects={}, anomalies=[],
        failed_configs=[], objective="max_throughput", constraints=[], budget=10,
    )
    md = build_markdown_report(report, ctx)
    assert "Anomalies" in md
    assert "high error" in md


@patch("src.recommend.run_claude_with_retry")
def test_run_recommendation_dry_run(mock_claude):
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        result = _make_result("1")
        result_dir = tmppath / "2024-01-01" / "throughput"
        result_dir.mkdir(parents=True)
        (result_dir / "test.json").write_text(result.model_dump_json(indent=2))

        report, ctx, prompt = run_recommendation(
            tmppath, dry_run_prompt=True
        )

        assert report is None
        assert ctx.total_runs == 1
        assert "JSON" in prompt
        mock_claude.assert_not_called()


@patch("src.recommend.run_claude_with_retry")
def test_run_recommendation_full(mock_claude):
    mock_claude.return_value = _make_report().model_dump()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        result = _make_result("1")
        result_dir = tmppath / "2024-01-01" / "throughput"
        result_dir.mkdir(parents=True)
        (result_dir / "test.json").write_text(result.model_dump_json(indent=2))

        report, ctx, prompt = run_recommendation(tmppath)

        assert report is not None
        assert report.executive_summary == "Test summary"
        mock_claude.assert_called_once()


@patch("src.recommend.run_claude_with_retry")
def test_run_recommendation_with_failures(mock_claude):
    mock_claude.return_value = _make_report().model_dump()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        result = _make_result("1")
        result_dir = tmppath / "2024-01-01" / "throughput"
        result_dir.mkdir(parents=True)
        (result_dir / "test.json").write_text(result.model_dump_json(indent=2))

        failures = [{"config_hash": "abc", "config": {"tp": 8}, "error": "OOM"}]
        (tmppath / "sweep_failures.json").write_text(json.dumps(failures))

        report, ctx, prompt = run_recommendation(
            tmppath, include_failures=True
        )

        assert len(ctx.failed_configs) == 1
