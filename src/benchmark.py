"""vLLM Benchmark Runner — core orchestration module."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np

from src.config import BenchmarkConfig, ServerConfig
from src.logging import get_logger
from src.metrics import MetricsCollector
from src.results import BenchmarkMetrics, BenchmarkResult, ResultStore
from src.server import VLLMServer
from src.sweep import SweepConfig, ParameterSweep
from src.workloads import (
    LatencyWorkload,
    LongContextWorkload,
    MixedWorkload,
    ThroughputWorkload,
    WorkloadProfile,
)

logger = get_logger(__name__)


class BenchmarkRunner:
    """Orchestrates benchmark runs across workload profiles."""

    def __init__(
        self,
        concurrency: int | None = None,
        request_rate: int | None = None,
    ):
        """Initialize benchmark runner.

        Args:
            concurrency: Override default concurrency for workloads.
            request_rate: Override default request rate for mixed workload.
        """
        self.concurrency = concurrency
        self.request_rate = request_rate

    def _create_workload(self, name: str) -> WorkloadProfile:
        """Create workload profile by name.

        Args:
            name: Workload profile name.

        Returns:
            WorkloadProfile instance.

        Raises:
            ValueError: If workload name is unknown.
        """
        if name == "throughput":
            concurrency = self.concurrency if self.concurrency is not None else 64
            return ThroughputWorkload(concurrency=concurrency)
        elif name == "latency":
            concurrency = self.concurrency if self.concurrency is not None else 1
            return LatencyWorkload(concurrency=concurrency)
        elif name == "mixed":
            request_rate = self.request_rate if self.request_rate is not None else 10
            return MixedWorkload(request_rate=request_rate)
        elif name == "long-context":
            concurrency = self.concurrency if self.concurrency is not None else 2
            return LongContextWorkload(concurrency=concurrency)
        else:
            raise ValueError(f"Unknown workload: {name}")

    async def run(self, config: BenchmarkConfig) -> BenchmarkResult:
        """Run a complete benchmark with the given configuration.

        This method orchestrates the full benchmark lifecycle:
        1. Start vLLM server with specified config
        2. Run warmup phase
        3. Collect metrics during measurement phase
        4. Aggregate metrics
        5. Cleanup and return results

        Args:
            config: Benchmark configuration.

        Returns:
            BenchmarkResult with collected metrics.
        """
        logger.info(
            "benchmark_started",
            model=config.model,
            workload=config.workload,
            duration=config.duration,
        )

        # Initialize metrics collector
        collector = MetricsCollector(f"http://localhost:{config.port}")

        try:
            async with VLLMServer(config.server, config.model, config.port):
                # Warmup phase
                logger.info("warmup_phase_started", duration=config.warmup_duration)
                await asyncio.sleep(config.warmup_duration)
                logger.info("warmup_phase_completed")

                # Measurement phase with workload execution
                logger.info("measurement_phase_started", duration=config.duration)
                start_time = asyncio.get_event_loop().time()

                # Create workload and execute in parallel with metrics collection
                workload = self._create_workload(config.workload)
                async with httpx.AsyncClient() as client:
                    # Run workload and metrics collection concurrently
                    workload_task = asyncio.create_task(
                        workload.run(
                            client=client,
                            base_url=f"http://localhost:{config.port}",
                            model=config.model,
                            duration=config.duration,
                        )
                    )
                    metrics_task = asyncio.create_task(
                        collector.collect_over_time(duration=config.duration, interval=5)
                    )

                    # Wait for both to complete
                    workload_result, snapshots = await asyncio.gather(
                        workload_task, metrics_task
                    )

                end_time = asyncio.get_event_loop().time()
                actual_duration = end_time - start_time
                logger.info(
                    "measurement_phase_completed",
                    snapshots=len(snapshots),
                    requests=workload_result.request_count,
                    errors=workload_result.errors,
                )

                # Aggregate metrics from both Prometheus and workload
                metrics = self._aggregate_metrics(snapshots, workload_result)

        except Exception as e:
            logger.error("benchmark_failed", error=str(e))
            raise

        # Create result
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

    def _aggregate_metrics(
        self, snapshots: list[dict[str, float]], workload_result
    ) -> BenchmarkMetrics:
        """Aggregate metrics from collected snapshots and workload results.

        Args:
            snapshots: List of metric snapshots collected over time.
            workload_result: WorkloadResult with per-request metrics.

        Returns:
            Aggregated BenchmarkMetrics.
        """
        metrics = BenchmarkMetrics()

        # Aggregate Prometheus metrics
        if snapshots:
            throughput_samples = []
            cache_usage_samples = []

            for snapshot in snapshots:
                # Look for common vLLM metric names
                if "vllm:avg_generation_throughput_toks_per_s" in snapshot:
                    throughput_samples.append(
                        snapshot["vllm:avg_generation_throughput_toks_per_s"]
                    )
                if "vllm:gpu_cache_usage_perc" in snapshot:
                    cache_usage_samples.append(snapshot["vllm:gpu_cache_usage_perc"])

            if throughput_samples:
                metrics.throughput_tps = float(np.mean(throughput_samples))

            if cache_usage_samples:
                metrics.gpu_cache_usage_avg = float(np.mean(cache_usage_samples))

        # Aggregate per-request latency metrics from workload
        if workload_result.latencies_ms:
            latencies = np.array(workload_result.latencies_ms)
            metrics.latency_p50_ms = float(np.percentile(latencies, 50))
            metrics.latency_p95_ms = float(np.percentile(latencies, 95))
            metrics.latency_p99_ms = float(np.percentile(latencies, 99))

        # Aggregate TTFT metrics
        if workload_result.ttft_ms:
            ttfts = np.array(workload_result.ttft_ms)
            metrics.ttft_p50_ms = float(np.percentile(ttfts, 50))
            metrics.ttft_p95_ms = float(np.percentile(ttfts, 95))

        # Calculate throughput from workload if not available from Prometheus
        if metrics.throughput_tps is None and workload_result.tokens_generated:
            total_tokens = sum(workload_result.tokens_generated)
            # Estimate duration from latencies (rough approximation)
            if workload_result.latencies_ms:
                max_latency_s = max(workload_result.latencies_ms) / 1000
                estimated_duration = max_latency_s
                if estimated_duration > 0:
                    metrics.throughput_tps = float(total_tokens / estimated_duration)

        return metrics

    async def run_sweep(
        self,
        sweep_config: SweepConfig,
        results_dir: str = "results",
        resume: bool = True,
        random_samples: int | None = None,
        on_progress: Callable | None = None,
    ) -> list[BenchmarkResult]:
        """Run a parameter sweep over configurations.

        Args:
            sweep_config: Sweep configuration with parameter grid.
            results_dir: Directory to save results.
            resume: If True, skip configs that already have results.
            random_samples: If set, randomly sample N configs instead of full grid.
            on_progress: Optional callback(current, total, result) called after each config.

        Returns:
            List of BenchmarkResults from completed configs.
        """
        logger.info(
            "sweep_started",
            model=sweep_config.model,
            workload=sweep_config.workload,
            parameters=sweep_config.parameters,
        )

        # Create parameter sweep
        sweep = ParameterSweep(
            param_grid=sweep_config.parameters, workload=sweep_config.workload
        )

        # Generate configs (grid or random)
        if random_samples is not None:
            configs = sweep.random_sample(random_samples)
            logger.info("random_sampling", samples=len(configs), requested=random_samples)
        else:
            configs = list(sweep.generate_configs())
            logger.info("grid_search", total_configs=len(configs))

        results: list[BenchmarkResult] = []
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

            # Skip if already completed (resume mode)
            if resume and sweep.is_completed(param_config, Path(results_dir)):
                logger.info("config_skipped", hash=config_hash, reason="already_completed")
                skipped += 1
                if on_progress:
                    on_progress(idx, len(configs), None)
                continue

            # Build BenchmarkConfig from sweep config + params
            try:
                server_config = ServerConfig(**param_config)
                benchmark_config = BenchmarkConfig(
                    model=sweep_config.model,
                    server=server_config,
                    workload=sweep_config.workload,
                    duration=sweep_config.duration,
                    warmup_duration=sweep_config.warmup_duration,
                )

                # Run benchmark
                result = await self.run(benchmark_config)

                # Save result
                store = ResultStore(results_dir)
                output_path = store.save(result)
                logger.info("config_completed", hash=config_hash, output=str(output_path))

                results.append(result)
                completed += 1

                # Call progress callback
                if on_progress:
                    on_progress(idx, len(configs), result)

            except Exception as e:
                logger.error(
                    "config_failed",
                    hash=config_hash,
                    params=param_config,
                    error=str(e),
                )
                # Continue to next config despite error
                if on_progress:
                    on_progress(idx, len(configs), None)
                continue

        logger.info(
            "sweep_completed",
            total_configs=len(configs),
            completed=completed,
            skipped=skipped,
            failed=len(configs) - completed - skipped,
        )

        return results
