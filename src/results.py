"""Result storage models and JSON persistence."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from src.config import ServerConfig

logger = logging.getLogger(__name__)


class BenchmarkMetrics(BaseModel):
    """Collected benchmark metrics.

    Attributes:
        throughput_tps: Throughput in tokens per second.
        latency_p50_ms: 50th percentile latency in milliseconds.
        latency_p95_ms: 95th percentile latency in milliseconds.
        latency_p99_ms: 99th percentile latency in milliseconds.
        ttft_p50_ms: 50th percentile time-to-first-token in milliseconds.
        ttft_p95_ms: 95th percentile time-to-first-token in milliseconds.
        gpu_cache_usage_avg: Average GPU cache usage percentage.
        gpu_memory_peak_gb: Peak GPU memory usage in GB.
        itl_p50_ms: Inter-token latency 50th percentile in milliseconds.
        itl_p95_ms: Inter-token latency 95th percentile in milliseconds.
        itl_p99_ms: Inter-token latency 99th percentile in milliseconds.
        ttft_p99_ms: Time-to-first-token 99th percentile in milliseconds.
        latency_mean_ms: Mean request latency in milliseconds.
        output_tps: Output tokens per second (distinct from total throughput).
        request_concurrency: Mean request concurrency during benchmark.
        total_requests: Total completed requests.
        total_errors: Total errored requests.
    """

    throughput_tps: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_p99_ms: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    gpu_cache_usage_avg: float | None = None
    gpu_memory_peak_gb: float | None = None
    request_count: int | None = None
    errors: int | None = None
    error_rate: float | None = None
    tokens_generated_total: int | None = None
    latency_sample_count: int | None = None
    metrics_scrape_count: int | None = None

    # GuideLLM-era metrics
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    itl_p99_ms: float | None = None
    ttft_p99_ms: float | None = None
    latency_mean_ms: float | None = None
    output_tps: float | None = None
    request_concurrency: float | None = None
    total_requests: int | None = None
    total_errors: int | None = None

    @classmethod
    def from_guidellm_metrics(
        cls,
        metrics: Any,
        server_metrics: dict[str, float] | None = None,
    ) -> BenchmarkMetrics:
        """Create BenchmarkMetrics from a GuideLLM GenerativeMetrics object.

        Args:
            metrics: A GuideLLM GenerativeMetrics object with nested stat accessors.
            server_metrics: Optional Prometheus server-side metrics dict.

        Returns:
            Populated BenchmarkMetrics instance.
        """

        def _safe_get(chain: str, obj: Any) -> float | None:
            """Walk a dot-separated attribute chain, returning None on failure."""
            current = obj
            for attr in chain.split("."):
                try:
                    current = getattr(current, attr)
                except (AttributeError, TypeError):
                    return None
            try:
                return float(current)
            except (TypeError, ValueError):
                return None

        def _safe_int(chain: str, obj: Any) -> int | None:
            val = _safe_get(chain, obj)
            return int(val) if val is not None else None

        # --- TTFT ---
        ttft_p50 = _safe_get(
            "time_to_first_token_ms.successful.percentiles.p50", metrics
        )
        ttft_p95 = _safe_get(
            "time_to_first_token_ms.successful.percentiles.p95", metrics
        )
        ttft_p99 = _safe_get(
            "time_to_first_token_ms.successful.percentiles.p99", metrics
        )

        # --- ITL ---
        itl_p50 = _safe_get(
            "inter_token_latency_ms.successful.percentiles.p50", metrics
        )
        itl_p95 = _safe_get(
            "inter_token_latency_ms.successful.percentiles.p95", metrics
        )
        itl_p99 = _safe_get(
            "inter_token_latency_ms.successful.percentiles.p99", metrics
        )

        # --- Request latency (GuideLLM reports in seconds, we store in ms) ---
        _lat_p50 = _safe_get(
            "request_latency.successful.percentiles.p50", metrics
        )
        _lat_p95 = _safe_get(
            "request_latency.successful.percentiles.p95", metrics
        )
        _lat_p99 = _safe_get(
            "request_latency.successful.percentiles.p99", metrics
        )
        _lat_mean = _safe_get("request_latency.successful.mean", metrics)
        lat_p50 = _lat_p50 * 1000 if _lat_p50 is not None else None
        lat_p95 = _lat_p95 * 1000 if _lat_p95 is not None else None
        lat_p99 = _lat_p99 * 1000 if _lat_p99 is not None else None
        lat_mean = _lat_mean * 1000 if _lat_mean is not None else None

        # --- Throughput & concurrency ---
        output_tps = _safe_get(
            "output_tokens_per_second.successful.mean", metrics
        )
        concurrency = _safe_get(
            "request_concurrency.successful.mean", metrics
        )

        # --- Counts ---
        total_requests = _safe_int(
            "request_latency.successful.count", metrics
        )
        total_errors = _safe_int("request_latency.errored.count", metrics)

        # --- Server-side (Prometheus) ---
        gpu_cache: float | None = None
        if server_metrics:
            raw = server_metrics.get("vllm:gpu_cache_usage_perc")
            if raw is not None:
                gpu_cache = raw * 100.0

        return cls(
            throughput_tps=output_tps,
            latency_p50_ms=lat_p50,
            latency_p95_ms=lat_p95,
            latency_p99_ms=lat_p99,
            ttft_p50_ms=ttft_p50,
            ttft_p95_ms=ttft_p95,
            ttft_p99_ms=ttft_p99,
            gpu_cache_usage_avg=gpu_cache,
            itl_p50_ms=itl_p50,
            itl_p95_ms=itl_p95,
            itl_p99_ms=itl_p99,
            latency_mean_ms=lat_mean,
            output_tps=output_tps,
            request_concurrency=concurrency,
            total_requests=total_requests,
            total_errors=total_errors,
        )


class BenchmarkResult(BaseModel):
    """Complete benchmark result with metadata and metrics.

    Attributes:
        run_id: Unique identifier for this benchmark run.
        timestamp: ISO timestamp of benchmark start.
        model: Model identifier.
        config: Server configuration used.
        workload: Workload profile name.
        metrics: Collected metrics.
        duration_seconds: Actual measurement duration.
    """

    run_id: UUID = Field(default_factory=uuid4)
    timestamp: datetime = Field(default_factory=datetime.now)
    model: str
    config: ServerConfig
    workload: str
    metrics: BenchmarkMetrics
    duration_seconds: float


class SweepFailure(BaseModel):
    config_hash: str
    config: dict
    error: str
    timestamp: datetime = Field(default_factory=datetime.now)


class ResultStore:
    """Store and load benchmark results as JSON files.

    Results are stored in directory structure: results/{date}/{workload}/{hash}.json
    """

    def __init__(self, base_dir: str | Path = "results"):
        """Initialize result store.

        Args:
            base_dir: Base directory for storing results.
        """
        self.base_dir = Path(base_dir)

    def save(self, result: BenchmarkResult) -> Path:
        """Save benchmark result to JSON file.

        Args:
            result: BenchmarkResult to save.

        Returns:
            Path to saved JSON file.
        """
        # Create directory structure: results/{date}/{workload}/
        date_str = result.timestamp.strftime("%Y-%m-%d")
        result_dir = self.base_dir / date_str / result.workload
        result_dir.mkdir(parents=True, exist_ok=True)

        # Generate deterministic hash from config
        config_hash = self._compute_hash(result)
        filename = f"{config_hash}.json"
        filepath = result_dir / filename

        # Write JSON
        with open(filepath, "w") as f:
            f.write(result.model_dump_json(indent=2))

        return filepath

    def load(self, path: str | Path) -> BenchmarkResult:
        """Load benchmark result from JSON file.

        Args:
            path: Path to JSON file.

        Returns:
            Loaded BenchmarkResult.
        """
        with open(path) as f:
            data = json.load(f)
        return BenchmarkResult(**data)

    def list_results(self, directory: str | Path) -> list[BenchmarkResult]:
        """List all results in a directory.

        Args:
            directory: Directory to search for result JSON files.

        Returns:
            List of loaded BenchmarkResults.
        """
        results: list[BenchmarkResult] = []
        dir_path = Path(directory)
        if not dir_path.exists():
            return results

        for json_file in dir_path.rglob("*.json"):
            try:
                results.append(self.load(json_file))
            except Exception:
                # Skip invalid JSON files
                continue

        return results

    def _compute_hash(self, result: BenchmarkResult) -> str:
        """Compute deterministic hash for result based on config.

        Args:
            result: BenchmarkResult to hash.

        Returns:
            Hex hash string (first 16 chars of run_id).
        """
        # Use run_id for uniqueness (deterministic hash would be better for deduplication,
        # but for Phase 1 we'll use run_id for simplicity)
        return str(result.run_id)[:16]
