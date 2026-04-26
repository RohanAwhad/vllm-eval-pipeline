"""vLLM Benchmark Runner — GuideLLM-based orchestration."""
from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from guidellm.benchmark import (
    BenchmarkGenerativeTextArgs,
    GenerativeBenchmarksReport,
    benchmark_generative_text,
)

from src.config import BenchmarkConfig, ServerConfig
from src.logging import get_logger
from src.metrics import MetricsCollector
from src.results import BenchmarkMetrics, BenchmarkResult, ResultStore, SweepFailure
from src.server import VLLMServer
from src.sweep import ParameterSweep, SweepConfig
from src.workloads import WorkloadConfig, get_workload_config

logger = get_logger(__name__)


class BenchmarkRunner:
    """Orchestrates benchmark runs using GuideLLM as the load generator."""

    def _select_best_benchmark(self, report: GenerativeBenchmarksReport) -> Any:
        """Pick the single best benchmark from a GuideLLM report."""
        if not report.benchmarks:
            return None

        if len(report.benchmarks) == 1:
            return report.benchmarks[0]

        # For sweep / multi-benchmark runs, pick highest output throughput
        best = None
        best_tps = -1.0
        for bench in report.benchmarks:
            tps = getattr(
                getattr(
                    getattr(bench.metrics, "output_tokens_per_second", None),
                    "successful",
                    None,
                ),
                "mean",
                None,
            )
            if tps is not None and float(tps) > best_tps:
                best_tps = float(tps)
                best = bench

        return best or report.benchmarks[-1]

    async def run(self, config: BenchmarkConfig) -> BenchmarkResult:
        """Run a complete benchmark with GuideLLM driving the workload."""
        wl = get_workload_config(config.workload)

        effective_profile = config.profile or wl.profile
        effective_data = config.data or wl.data
        effective_rate = config.rate if config.rate is not None else wl.rate
        detect_saturation = config.detect_saturation and wl.detect_saturation

        logger.info(
            "benchmark_started",
            model=config.model,
            workload=config.workload,
            profile=effective_profile,
            duration=config.duration,
        )

        output_dir = config.guidellm_output_dir or tempfile.mkdtemp(prefix="guidellm_")

        args = BenchmarkGenerativeTextArgs(
            backend_kwargs={"target": f"http://localhost:{config.port}", "model": config.model},
            data=[effective_data],
            profile=effective_profile,
            max_seconds=config.duration,
            rate=effective_rate,
            warmup=config.warmup_duration,
            outputs=config.output_formats,
            output_dir=output_dir,
            over_saturation={"enabled": True} if detect_saturation else None,
        )

        collector = MetricsCollector(f"http://localhost:{config.port}")

        try:
            async with VLLMServer(config.server, config.model, config.port):
                logger.info("guidellm_benchmark_starting", profile=effective_profile)

                # Estimate how long metrics collection should run
                estimated_duration = config.duration * (10 if effective_profile == "sweep" else 1)
                total_collection_time = estimated_duration + config.warmup_duration

                guidellm_task = asyncio.create_task(benchmark_generative_text(args=args))
                metrics_task = asyncio.create_task(
                    collector.collect_over_time(duration=total_collection_time, interval=5)
                )

                (report, output_results), snapshots = await asyncio.gather(
                    guidellm_task, metrics_task
                )

                logger.info(
                    "guidellm_benchmark_completed",
                    num_benchmarks=len(report.benchmarks) if report.benchmarks else 0,
                    num_snapshots=len(snapshots),
                )

        except Exception as e:
            logger.error("benchmark_failed", error=str(e))
            raise

        # Average server-side Prometheus metrics across all snapshots
        avg_server_metrics = self._average_server_metrics(snapshots)

        # Extract the best benchmark from the report
        best = self._select_best_benchmark(report)
        if best is not None:
            metrics = BenchmarkMetrics.from_guidellm_metrics(best.metrics, avg_server_metrics)
            actual_duration = float(best.duration) if best.duration else float(config.duration)
        else:
            logger.warning("no_benchmarks_in_report")
            metrics = BenchmarkMetrics()
            actual_duration = float(config.duration)

        # Persist the native GuideLLM report alongside our result
        self._save_guidellm_report(report, output_dir)

        result = BenchmarkResult(
            model=config.model,
            config=config.server,
            workload=config.workload,
            metrics=metrics,
            duration_seconds=actual_duration,
        )

        logger.info(
            "benchmark_completed",
            throughput=metrics.throughput_tps,
            latency_p95=metrics.latency_p95_ms,
        )

        return result

    async def run_sweep(
        self,
        sweep_config: SweepConfig,
        results_dir: str = "results",
        resume: bool = True,
        random_samples: int | None = None,
        on_progress: Callable | None = None,
    ) -> tuple[list[BenchmarkResult], list[SweepFailure]]:
        """Run a parameter sweep over server configurations."""
        logger.info(
            "sweep_started",
            model=sweep_config.model,
            workload=sweep_config.workload,
            parameters=sweep_config.parameters,
        )

        sweep = ParameterSweep(
            param_grid=sweep_config.parameters, workload=sweep_config.workload
        )

        if random_samples is not None:
            configs = sweep.random_sample(random_samples)
            logger.info("random_sampling", samples=len(configs), requested=random_samples)
        else:
            configs = list(sweep.generate_configs())
            logger.info("grid_search", total_configs=len(configs))

        results: list[BenchmarkResult] = []
        failures: list[SweepFailure] = []
        completed = 0
        skipped = 0

        for idx, param_config in enumerate(configs, 1):
            config_hash = sweep.config_hash(param_config)
            logger.info(
                "config_processing",
                index=idx,
                total=len(configs),
                hash=config_hash,
                params=param_config,
            )

            if resume and sweep.is_completed(param_config, Path(results_dir)):
                logger.info("config_skipped", hash=config_hash, reason="already_completed")
                skipped += 1
                if on_progress:
                    on_progress(idx, len(configs), None)
                continue

            try:
                server_config = ServerConfig(**param_config)
                benchmark_config = BenchmarkConfig(
                    model=sweep_config.model,
                    server=server_config,
                    workload=sweep_config.workload,
                    duration=sweep_config.duration,
                    warmup_duration=sweep_config.warmup_duration,
                )

                result = await self.run(benchmark_config)

                store = ResultStore(results_dir)
                output_path = store.save(result)
                logger.info("config_completed", hash=config_hash, output=str(output_path))

                results.append(result)
                completed += 1

                if on_progress:
                    on_progress(idx, len(configs), result)

            except Exception as e:
                logger.error(
                    "config_failed",
                    hash=config_hash,
                    params=param_config,
                    error=str(e),
                )
                failures.append(SweepFailure(
                    config_hash=config_hash,
                    config=param_config,
                    error=str(e),
                ))
                if on_progress:
                    on_progress(idx, len(configs), None)
                continue

        logger.info(
            "sweep_completed",
            total_configs=len(configs),
            completed=completed,
            skipped=skipped,
            failed=len(failures),
        )

        # Persist failures manifest
        if failures:
            failures_dir = Path(results_dir)
            failures_dir.mkdir(parents=True, exist_ok=True)
            failures_path = failures_dir / "sweep_failures.json"
            import json as _json
            existing: list[dict] = []
            if failures_path.exists():
                existing = _json.loads(failures_path.read_text())
            existing.extend([f.model_dump(mode="json") for f in failures])
            failures_path.write_text(_json.dumps(existing, indent=2, default=str))

        return results, failures

    @staticmethod
    def _average_server_metrics(snapshots: list[dict[str, float]]) -> dict[str, float] | None:
        """Average Prometheus metric snapshots into a single dict."""
        if not snapshots:
            return None

        accum: dict[str, list[float]] = {}
        for snap in snapshots:
            for key, val in snap.items():
                accum.setdefault(key, []).append(val)

        return {key: float(np.mean(vals)) for key, vals in accum.items()}

    @staticmethod
    def _save_guidellm_report(report: GenerativeBenchmarksReport, output_dir: str) -> None:
        """Persist the raw GuideLLM report as JSON for later analysis."""
        try:
            out_path = Path(output_dir) / "guidellm_report.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(report.model_dump_json(indent=2))
            logger.info("guidellm_report_saved", path=str(out_path))
        except Exception as e:
            logger.warning("guidellm_report_save_failed", error=str(e))
