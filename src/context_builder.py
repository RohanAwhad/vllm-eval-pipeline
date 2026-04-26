"""Build compact analysis context for Claude consumption."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.analyzer import ResultAnalyzer
from src.results import BenchmarkResult


class AnomalyFlag(BaseModel):
    kind: str
    description: str
    config_hash: str
    value: float | None = None


class AnalysisContext(BaseModel):
    model: str
    workload: str
    total_runs: int
    date_range: tuple[str, str]
    top_by_throughput: list[dict[str, Any]]
    top_by_latency: list[dict[str, Any]]
    top_by_balanced: list[dict[str, Any]]
    pareto_frontier: list[dict[str, Any]]
    parameter_effects: dict[str, dict[str, dict]]
    anomalies: list[AnomalyFlag]
    failed_configs: list[dict[str, Any]]
    objective: str
    constraints: list[str]
    budget: int


def _result_to_compact(r: BenchmarkResult) -> dict[str, Any]:
    cfg = r.config.model_dump()
    m = r.metrics.model_dump(exclude_none=True)
    return {"config": cfg, "metrics": m, "run_id": str(r.run_id)[:8]}


def _detect_anomalies(results: list[BenchmarkResult]) -> list[AnomalyFlag]:
    flags: list[AnomalyFlag] = []
    for r in results:
        rid = str(r.run_id)[:8]
        m = r.metrics

        if m.error_rate is not None and m.error_rate > 0.1:
            flags.append(AnomalyFlag(
                kind="high_error_rate",
                description=f"Error rate {m.error_rate:.1%} exceeds 10% threshold",
                config_hash=rid,
                value=m.error_rate,
            ))

        if m.request_count is not None and m.request_count < 10:
            flags.append(AnomalyFlag(
                kind="low_request_volume",
                description=f"Only {m.request_count} requests completed",
                config_hash=rid,
                value=float(m.request_count),
            ))

        if m.gpu_cache_usage_avg is not None and m.gpu_cache_usage_avg > 95:
            flags.append(AnomalyFlag(
                kind="cache_saturation",
                description=f"GPU cache usage at {m.gpu_cache_usage_avg:.1f}%",
                config_hash=rid,
                value=m.gpu_cache_usage_avg,
            ))

        if (
            m.throughput_tps is not None
            and m.latency_p95_ms is not None
            and m.throughput_tps > 0
            and m.latency_p95_ms < 1.0
        ):
            flags.append(AnomalyFlag(
                kind="suspiciously_low_latency",
                description=f"P95 latency {m.latency_p95_ms:.2f}ms looks unrealistically low",
                config_hash=rid,
                value=m.latency_p95_ms,
            ))

    return flags


def build_analysis_context(
    analyzer: ResultAnalyzer,
    *,
    objective: str = "max_throughput",
    constraints: list[str] | None = None,
    budget: int = 10,
    top_n: int = 20,
    failed_configs: list[dict[str, Any]] | None = None,
) -> AnalysisContext:
    results = analyzer.results
    if not results:
        return AnalysisContext(
            model="",
            workload="",
            total_runs=0,
            date_range=("", ""),
            top_by_throughput=[],
            top_by_latency=[],
            top_by_balanced=[],
            pareto_frontier=[],
            parameter_effects={},
            anomalies=[],
            failed_configs=failed_configs or [],
            objective=objective,
            constraints=constraints or [],
            budget=budget,
        )

    model = results[0].model
    workload = results[0].workload
    timestamps = sorted(r.timestamp for r in results)
    date_range = (
        timestamps[0].strftime("%Y-%m-%d %H:%M"),
        timestamps[-1].strftime("%Y-%m-%d %H:%M"),
    )

    top_throughput = [_result_to_compact(r) for r in analyzer.find_optimal("max_throughput")[:top_n]]
    top_latency = [_result_to_compact(r) for r in analyzer.find_optimal("min_latency")[:top_n]]
    top_balanced = [_result_to_compact(r) for r in analyzer.find_optimal("balanced")[:top_n]]
    pareto = [_result_to_compact(r) for r in analyzer.pareto_frontier()]

    tunable_params = [
        "tensor_parallel_size",
        "max_num_seqs",
        "gpu_memory_utilization",
        "enforce_eager",
        "enable_chunked_prefill",
    ]
    param_effects: dict[str, dict[str, dict]] = {}
    for param in tunable_params:
        agg = analyzer.aggregate_by_parameter(param)
        if agg:
            param_effects[param] = agg

    anomalies = _detect_anomalies(results)

    return AnalysisContext(
        model=model,
        workload=workload,
        total_runs=len(results),
        date_range=date_range,
        top_by_throughput=top_throughput,
        top_by_latency=top_latency,
        top_by_balanced=top_balanced,
        pareto_frontier=pareto,
        parameter_effects=param_effects,
        anomalies=anomalies,
        failed_configs=failed_configs or [],
        objective=objective,
        constraints=constraints or [],
        budget=budget,
    )


def build_prompt(ctx: AnalysisContext) -> str:
    context_json = ctx.model_dump_json(indent=2)
    return f"""You are a vLLM performance tuning expert. Analyze the following benchmark results and recommend optimal configurations.

## Context
{context_json}

## Instructions
1. Identify the best configurations for the stated objective: {ctx.objective}
2. Explain tradeoffs between throughput and latency for the top configs
3. Flag any anomalies or suspicious results
4. Recommend the next set of experiments to refine the search space
5. If constraints are specified, ensure recommendations satisfy them: {ctx.constraints}
6. You have a budget of {ctx.budget} experiments for the next sweep

## Output Format
Respond with ONLY valid JSON matching this exact schema (no markdown, no code fences):
{{
  "executive_summary": "string — 2-3 sentence overview",
  "best_configs": [
    {{
      "config": {{"tensor_parallel_size": int, "max_num_seqs": int, "gpu_memory_utilization": float, ...}},
      "why": "string",
      "expected_benefit": "string",
      "expected_downside": "string",
      "confidence": "high|medium|low",
      "supporting_evidence": "string — cite specific run_ids and metrics"
    }}
  ],
  "tradeoffs": ["string — each a tradeoff observation"],
  "anomalies": [
    {{
      "description": "string",
      "likely_cause": "string",
      "severity": "high|medium|low"
    }}
  ],
  "recommended_next_experiments": [
    {{
      "config": {{"tensor_parallel_size": int, "max_num_seqs": int, "gpu_memory_utilization": float, ...}},
      "rationale": "string"
    }}
  ],
  "next_sweep": {{
    "parameters": {{"param_name": [value1, value2, ...]}},
    "rationale": "string"
  }},
  "confidence": "high|medium|low",
  "open_questions": ["string"]
}}"""
