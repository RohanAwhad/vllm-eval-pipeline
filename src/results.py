"""Result storage models and JSON persistence."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from src.config import ServerConfig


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
    """

    throughput_tps: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_p99_ms: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    gpu_cache_usage_avg: float | None = None
    gpu_memory_peak_gb: float | None = None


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
