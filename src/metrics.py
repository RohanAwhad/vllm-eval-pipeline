"""Prometheus metrics collection from vLLM server."""
from __future__ import annotations

import asyncio

import httpx
from prometheus_client.parser import text_string_to_metric_families


class MetricsCollector:
    """Collect Prometheus metrics from vLLM server.

    Attributes:
        base_url: Base URL of the vLLM server (e.g., 'http://localhost:8000').
    """

    def __init__(self, base_url: str):
        """Initialize metrics collector.

        Args:
            base_url: Base URL of the vLLM server.
        """
        self.base_url = base_url.rstrip("/")

    async def scrape(self) -> dict[str, float]:
        """Scrape metrics from /metrics endpoint.

        Returns:
            Dictionary mapping metric name to value (for gauge metrics only).
        """
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/metrics", timeout=10.0)
            response.raise_for_status()
            metrics_text = response.text

        # Parse Prometheus text format
        metrics = {}
        for family in text_string_to_metric_families(metrics_text):
            # Only collect vllm-prefixed gauge metrics
            if family.name.startswith("vllm:") and family.type == "gauge":
                for sample in family.samples:
                    metrics[sample.name] = sample.value

        return metrics

    async def collect_over_time(
        self, duration: int, interval: int = 5
    ) -> list[dict[str, float]]:
        """Collect metrics at regular intervals over a duration.

        Args:
            duration: Total duration in seconds.
            interval: Scrape interval in seconds.

        Returns:
            List of metric snapshots.
        """
        snapshots = []
        end_time = asyncio.get_event_loop().time() + duration

        while asyncio.get_event_loop().time() < end_time:
            try:
                snapshot = await self.scrape()
                snapshots.append(snapshot)
            except Exception:
                # Continue on error (server might be temporarily unavailable)
                pass

            await asyncio.sleep(interval)

        return snapshots
