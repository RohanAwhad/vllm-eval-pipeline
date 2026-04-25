"""vLLM Benchmark Runner — core orchestration module."""
from __future__ import annotations

import asyncio

import numpy as np

from src.config import BenchmarkConfig
from src.logging import get_logger
from src.metrics import MetricsCollector
from src.results import BenchmarkMetrics, BenchmarkResult
from src.server import VLLMServer

logger = get_logger(__name__)


class BenchmarkRunner:
    """Orchestrates benchmark runs across workload profiles."""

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

                # Measurement phase
                logger.info("measurement_phase_started", duration=config.duration)
                start_time = asyncio.get_event_loop().time()
                snapshots = await collector.collect_over_time(
                    duration=config.duration, interval=5
                )
                end_time = asyncio.get_event_loop().time()
                actual_duration = end_time - start_time
                logger.info("measurement_phase_completed", snapshots=len(snapshots))

                # Aggregate metrics
                metrics = self._aggregate_metrics(snapshots)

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

    def _aggregate_metrics(self, snapshots: list[dict[str, float]]) -> BenchmarkMetrics:
        """Aggregate metrics from collected snapshots.

        Args:
            snapshots: List of metric snapshots collected over time.

        Returns:
            Aggregated BenchmarkMetrics.
        """
        if not snapshots:
            return BenchmarkMetrics()

        # Extract time-series data
        throughput_samples = []
        cache_usage_samples = []

        for snapshot in snapshots:
            # Look for common vLLM metric names
            if "vllm:avg_generation_throughput_toks_per_s" in snapshot:
                throughput_samples.append(snapshot["vllm:avg_generation_throughput_toks_per_s"])
            if "vllm:gpu_cache_usage_perc" in snapshot:
                cache_usage_samples.append(snapshot["vllm:gpu_cache_usage_perc"])

        # Calculate aggregates
        metrics = BenchmarkMetrics()

        if throughput_samples:
            metrics.throughput_tps = float(np.mean(throughput_samples))

        if cache_usage_samples:
            metrics.gpu_cache_usage_avg = float(np.mean(cache_usage_samples))

        # Note: Latency metrics will be populated in Phase 2 when we have actual
        # workload execution with per-request timing
        return metrics
