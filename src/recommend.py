"""Output contract models for Claude recommendations and the recommend pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, field_validator

from src.analyzer import ResultAnalyzer
from src.claude_runner import run_claude_with_retry
from src.config import ServerConfig
from src.context_builder import AnalysisContext, build_analysis_context, build_prompt
from src.logging import get_logger
from src.sweep import SweepConfig

logger = get_logger(__name__)


class RecommendedConfig(BaseModel):
    config: dict[str, Any]
    why: str
    expected_benefit: str
    expected_downside: str
    confidence: str
    supporting_evidence: str

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: str) -> str:
        if v not in {"high", "medium", "low"}:
            raise ValueError(f"confidence must be high/medium/low, got {v}")
        return v


class AnomalyReport(BaseModel):
    description: str
    likely_cause: str
    severity: str


class NextExperiment(BaseModel):
    config: dict[str, Any]
    rationale: str


class NextSweep(BaseModel):
    parameters: dict[str, list]
    rationale: str


class RecommendationReport(BaseModel):
    executive_summary: str
    best_configs: list[RecommendedConfig]
    tradeoffs: list[str]
    anomalies: list[AnomalyReport]
    recommended_next_experiments: list[NextExperiment]
    next_sweep: NextSweep | None = None
    confidence: str
    open_questions: list[str]

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: str) -> str:
        if v not in {"high", "medium", "low"}:
            raise ValueError(f"confidence must be high/medium/low, got {v}")
        return v


def validate_recommended_configs(report: RecommendationReport) -> list[str]:
    """Validate that each recommended config can produce a valid ServerConfig."""
    warnings: list[str] = []
    for i, rec in enumerate(report.best_configs):
        try:
            ServerConfig(**rec.config)
        except Exception as e:
            warnings.append(f"best_configs[{i}]: invalid ServerConfig: {e}")

    for i, exp in enumerate(report.recommended_next_experiments):
        try:
            ServerConfig(**exp.config)
        except Exception as e:
            warnings.append(f"recommended_next_experiments[{i}]: invalid ServerConfig: {e}")

    return warnings


def validate_next_sweep(report: RecommendationReport, ctx: AnalysisContext) -> list[str]:
    """Validate that next_sweep parameters map to valid SweepConfig."""
    if report.next_sweep is None:
        return []

    warnings: list[str] = []
    sweep_dict = {
        "model": ctx.model,
        "workload": ctx.workload,
        "parameters": report.next_sweep.parameters,
    }
    try:
        sc = SweepConfig(**sweep_dict)
        from src.sweep import ParameterSweep
        ps = ParameterSweep(param_grid=sc.parameters, workload=sc.workload)
        for cfg in ps.generate_configs():
            ps.validate_config(cfg)
    except Exception as e:
        warnings.append(f"next_sweep: invalid sweep config: {e}")

    return warnings


def build_next_sweep_yaml(
    report: RecommendationReport,
    ctx: AnalysisContext,
) -> dict[str, Any] | None:
    if report.next_sweep is None:
        return None

    return {
        "model": ctx.model,
        "workload": ctx.workload,
        "duration": 300,
        "warmup_duration": 60,
        "parameters": report.next_sweep.parameters,
    }


def build_markdown_report(report: RecommendationReport, ctx: AnalysisContext) -> str:
    lines: list[str] = []
    lines.append(f"# Benchmark Recommendation Report")
    lines.append(f"")
    lines.append(f"**Model:** {ctx.model}  ")
    lines.append(f"**Workload:** {ctx.workload}  ")
    lines.append(f"**Objective:** {ctx.objective}  ")
    lines.append(f"**Total runs analyzed:** {ctx.total_runs}  ")
    lines.append(f"**Date range:** {ctx.date_range[0]} to {ctx.date_range[1]}  ")
    lines.append(f"**Confidence:** {report.confidence}")
    lines.append(f"")
    lines.append(f"## Executive Summary")
    lines.append(f"")
    lines.append(report.executive_summary)
    lines.append(f"")

    if report.best_configs:
        lines.append(f"## Best Configurations")
        lines.append(f"")
        for i, cfg in enumerate(report.best_configs, 1):
            lines.append(f"### #{i} (confidence: {cfg.confidence})")
            lines.append(f"")
            lines.append(f"**Config:** `{json.dumps(cfg.config)}`  ")
            lines.append(f"**Why:** {cfg.why}  ")
            lines.append(f"**Expected benefit:** {cfg.expected_benefit}  ")
            lines.append(f"**Expected downside:** {cfg.expected_downside}  ")
            lines.append(f"**Evidence:** {cfg.supporting_evidence}")
            lines.append(f"")

    if report.tradeoffs:
        lines.append(f"## Tradeoffs")
        lines.append(f"")
        for t in report.tradeoffs:
            lines.append(f"- {t}")
        lines.append(f"")

    if report.anomalies:
        lines.append(f"## Anomalies")
        lines.append(f"")
        for a in report.anomalies:
            lines.append(f"- **[{a.severity}]** {a.description}: {a.likely_cause}")
        lines.append(f"")

    if report.recommended_next_experiments:
        lines.append(f"## Recommended Next Experiments")
        lines.append(f"")
        for i, exp in enumerate(report.recommended_next_experiments, 1):
            lines.append(f"{i}. `{json.dumps(exp.config)}` — {exp.rationale}")
        lines.append(f"")

    if report.next_sweep:
        lines.append(f"## Suggested Next Sweep")
        lines.append(f"")
        lines.append(f"**Rationale:** {report.next_sweep.rationale}")
        lines.append(f"")
        lines.append(f"```yaml")
        sweep_yaml = build_next_sweep_yaml(report, ctx)
        if sweep_yaml:
            lines.append(yaml.dump(sweep_yaml, default_flow_style=False).strip())
        lines.append(f"```")
        lines.append(f"")

    if report.open_questions:
        lines.append(f"## Open Questions")
        lines.append(f"")
        for q in report.open_questions:
            lines.append(f"- {q}")
        lines.append(f"")

    return "\n".join(lines)


def run_recommendation(
    results_dir: Path,
    *,
    workload: str | None = None,
    objective: str = "max_throughput",
    constraints: list[str] | None = None,
    budget: int = 10,
    top_n: int = 20,
    include_failures: bool = False,
    model: str = "opus-4-6",
    timeout: int = 120,
    dry_run_prompt: bool = False,
) -> tuple[RecommendationReport | None, AnalysisContext, str]:
    """Run the full recommendation pipeline.

    Returns (report, context, prompt).
    If dry_run_prompt is True, report is None.
    """
    analyzer = ResultAnalyzer.from_directory(results_dir, workload=workload)

    failed_configs: list[dict[str, Any]] = []
    if include_failures:
        failures_path = results_dir / "sweep_failures.json"
        if failures_path.exists():
            failed_configs = json.loads(failures_path.read_text())

    ctx = build_analysis_context(
        analyzer,
        objective=objective,
        constraints=constraints,
        budget=budget,
        top_n=top_n,
        failed_configs=failed_configs,
    )

    prompt = build_prompt(ctx)

    if dry_run_prompt:
        return None, ctx, prompt

    raw_output = run_claude_with_retry(prompt, model=model, timeout=timeout)
    report = RecommendationReport(**raw_output)

    config_warnings = validate_recommended_configs(report)
    sweep_warnings = validate_next_sweep(report, ctx)

    for w in config_warnings + sweep_warnings:
        logger.warning("validation_warning", warning=w)

    return report, ctx, prompt
