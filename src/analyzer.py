"""Result analysis and optimal configuration identification."""
from __future__ import annotations

from pathlib import Path

from src.results import BenchmarkResult, ResultStore


class ResultAnalyzer:
    """Analyze benchmark results to find optimal configurations.

    Attributes:
        results: List of benchmark results to analyze.
    """

    def __init__(self, results: list[BenchmarkResult]):
        """Initialize analyzer with results.

        Args:
            results: List of BenchmarkResult objects to analyze.
        """
        self.results = results

    @classmethod
    def from_directory(
        cls, path: Path, workload: str | None = None
    ) -> ResultAnalyzer:
        """Load results from a directory, optionally filtering by workload.

        Args:
            path: Directory containing benchmark result JSON files.
            workload: Optional workload name to filter by.

        Returns:
            ResultAnalyzer instance with loaded results.
        """
        store = ResultStore()
        results = store.list_results(path)

        # Filter by workload if specified
        if workload is not None:
            results = [r for r in results if r.workload == workload]

        return cls(results)

    def find_optimal(
        self, objective: str = "max_throughput"
    ) -> list[BenchmarkResult]:
        """Find optimal configurations sorted by objective.

        Args:
            objective: Optimization objective. One of:
                - "max_throughput": Sort by throughput_tps descending
                - "min_latency": Sort by latency_p95_ms ascending
                - "balanced": Sort by throughput/latency ratio descending

        Returns:
            List of results sorted by objective (best first).

        Raises:
            ValueError: If objective is not recognized.
        """
        if objective == "max_throughput":
            # Sort by throughput descending (highest first)
            return sorted(
                [r for r in self.results if r.metrics.throughput_tps is not None],
                key=lambda r: r.metrics.throughput_tps or 0,
                reverse=True,
            )
        elif objective == "min_latency":
            # Sort by P95 latency ascending (lowest first)
            return sorted(
                [r for r in self.results if r.metrics.latency_p95_ms is not None],
                key=lambda r: r.metrics.latency_p95_ms or float("inf"),
            )
        elif objective == "balanced":
            # Sort by throughput/latency ratio descending (higher is better)
            # Filter to results with both metrics
            valid_results = [
                r
                for r in self.results
                if r.metrics.throughput_tps is not None
                and r.metrics.latency_p95_ms is not None
                and r.metrics.latency_p95_ms > 0
            ]
            return sorted(
                valid_results,
                key=lambda r: (r.metrics.throughput_tps or 0)
                / (r.metrics.latency_p95_ms or 1),
                reverse=True,
            )
        else:
            raise ValueError(
                f"Unknown objective: {objective}. "
                f"Expected one of: max_throughput, min_latency, balanced"
            )

    def comparison_table(self, top_n: int = 10) -> list[dict]:
        """Generate comparison data for top N results.

        Args:
            top_n: Number of top results to include.

        Returns:
            List of dicts with keys: rank, tp_size, max_num_seqs,
            gpu_mem_util, throughput_tps, latency_p95_ms, gpu_cache_usage.
        """
        # Use max_throughput as default objective for comparison table
        optimal = self.find_optimal("max_throughput")[:top_n]

        table_data = []
        for rank, result in enumerate(optimal, 1):
            table_data.append(
                {
                    "rank": rank,
                    "tp_size": result.config.tensor_parallel_size,
                    "max_num_seqs": result.config.max_num_seqs,
                    "gpu_mem_util": result.config.gpu_memory_utilization,
                    "throughput_tps": result.metrics.throughput_tps,
                    "latency_p95_ms": result.metrics.latency_p95_ms,
                    "gpu_cache_usage": result.metrics.gpu_cache_usage_avg,
                }
            )

        return table_data

    def pareto_frontier(self) -> list[BenchmarkResult]:
        """Find Pareto-optimal configs on throughput vs latency tradeoff.

        A config is Pareto-optimal if no other config has both higher
        throughput AND lower latency.

        Returns:
            List of Pareto-optimal results sorted by throughput descending.
        """
        # Filter to results with both throughput and latency metrics
        valid_results = [
            r
            for r in self.results
            if r.metrics.throughput_tps is not None
            and r.metrics.latency_p95_ms is not None
        ]

        pareto_optimal = []
        for result in valid_results:
            is_dominated = False
            for other in valid_results:
                if other is result:
                    continue

                # Check if 'other' dominates 'result'
                # (higher throughput AND lower latency)
                if (
                    (other.metrics.throughput_tps or 0)
                    > (result.metrics.throughput_tps or 0)
                    and (other.metrics.latency_p95_ms or float("inf"))
                    < (result.metrics.latency_p95_ms or float("inf"))
                ):
                    is_dominated = True
                    break

            if not is_dominated:
                pareto_optimal.append(result)

        # Sort by throughput descending
        return sorted(
            pareto_optimal,
            key=lambda r: r.metrics.throughput_tps or 0,
            reverse=True,
        )

    def aggregate_by_parameter(self, param_name: str) -> dict[str, dict]:
        """Group results by a single parameter and compute averages.

        Args:
            param_name: Name of the parameter to group by (e.g., "tensor_parallel_size").

        Returns:
            Dict mapping parameter value to average metrics dict with keys:
            count, avg_throughput, avg_latency_p95, avg_gpu_cache_usage.

        Raises:
            AttributeError: If parameter name does not exist on ServerConfig.
        """
        # Validate parameter name exists
        if not hasattr(self.results[0].config if self.results else None, param_name):
            if not self.results:
                return {}
            # Try to access to trigger AttributeError with proper message
            getattr(self.results[0].config, param_name)

        # Group results by parameter value
        groups: dict[str, list[BenchmarkResult]] = {}
        for result in self.results:
            param_value = str(getattr(result.config, param_name))
            if param_value not in groups:
                groups[param_value] = []
            groups[param_value].append(result)

        # Compute averages for each group
        aggregated: dict[str, dict] = {}
        for param_value, group_results in groups.items():
            # Filter non-None values for averaging
            throughputs = [
                r.metrics.throughput_tps
                for r in group_results
                if r.metrics.throughput_tps is not None
            ]
            latencies = [
                r.metrics.latency_p95_ms
                for r in group_results
                if r.metrics.latency_p95_ms is not None
            ]
            cache_usages = [
                r.metrics.gpu_cache_usage_avg
                for r in group_results
                if r.metrics.gpu_cache_usage_avg is not None
            ]

            aggregated[param_value] = {
                "count": len(group_results),
                "avg_throughput": sum(throughputs) / len(throughputs) if throughputs else None,
                "avg_latency_p95": sum(latencies) / len(latencies) if latencies else None,
                "avg_gpu_cache_usage": (
                    sum(cache_usages) / len(cache_usages) if cache_usages else None
                ),
            }

        return aggregated
