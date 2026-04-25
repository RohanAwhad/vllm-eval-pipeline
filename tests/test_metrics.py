"""Tests for Prometheus metrics collector."""
from __future__ import annotations

import pytest

from src.metrics import MetricsCollector


@pytest.mark.asyncio
async def test_metrics_collector_scrape_with_mock(httpx_mock):
    """Test MetricsCollector.scrape() with mocked HTTP response."""
    # Sample Prometheus text format with vLLM metrics
    prometheus_text = """# HELP vllm:avg_generation_throughput_toks_per_s Average generation throughput
# TYPE vllm:avg_generation_throughput_toks_per_s gauge
vllm:avg_generation_throughput_toks_per_s 1234.56

# HELP vllm:gpu_cache_usage_perc GPU cache usage percentage
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc 75.5

# HELP vllm:num_requests_running Number of running requests
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 8.0

# HELP non_vllm_metric Some other metric
# TYPE non_vllm_metric gauge
non_vllm_metric 100.0

# HELP vllm:counter_metric A counter metric (should be ignored)
# TYPE vllm:counter_metric counter
vllm:counter_metric 42.0
"""

    httpx_mock.add_response(
        method="GET",
        url="http://localhost:8000/metrics",
        text=prometheus_text,
    )

    collector = MetricsCollector("http://localhost:8000")
    metrics = await collector.scrape()

    # Should only collect vLLM gauge metrics
    assert "vllm:avg_generation_throughput_toks_per_s" in metrics
    assert metrics["vllm:avg_generation_throughput_toks_per_s"] == 1234.56

    assert "vllm:gpu_cache_usage_perc" in metrics
    assert metrics["vllm:gpu_cache_usage_perc"] == 75.5

    assert "vllm:num_requests_running" in metrics
    assert metrics["vllm:num_requests_running"] == 8.0

    # Non-vLLM metrics should not be included
    assert "non_vllm_metric" not in metrics

    # Counter metrics should not be included (only gauges)
    assert "vllm:counter_metric" not in metrics


@pytest.mark.asyncio
async def test_metrics_collector_scrape_empty(httpx_mock):
    """Test MetricsCollector.scrape() with empty response."""
    httpx_mock.add_response(
        method="GET",
        url="http://localhost:8000/metrics",
        text="",
    )

    collector = MetricsCollector("http://localhost:8000")
    metrics = await collector.scrape()

    assert metrics == {}


@pytest.mark.asyncio
async def test_metrics_collector_scrape_no_vllm_metrics(httpx_mock):
    """Test MetricsCollector.scrape() with no vLLM metrics."""
    prometheus_text = """# HELP other_metric Some metric
# TYPE other_metric gauge
other_metric 123.45
"""

    httpx_mock.add_response(
        method="GET",
        url="http://localhost:8000/metrics",
        text=prometheus_text,
    )

    collector = MetricsCollector("http://localhost:8000")
    metrics = await collector.scrape()

    assert metrics == {}


@pytest.mark.asyncio
async def test_metrics_collector_base_url_trailing_slash():
    """Test MetricsCollector handles base URL with trailing slash."""
    collector = MetricsCollector("http://localhost:8000/")
    assert collector.base_url == "http://localhost:8000"


@pytest.mark.asyncio
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
async def test_metrics_collector_collect_over_time(httpx_mock):
    """Test MetricsCollector.collect_over_time() collects multiple snapshots."""
    prometheus_text = """# TYPE vllm:throughput gauge
vllm:throughput 1000.0
"""

    # Mock the metrics endpoint to return the same response multiple times
    httpx_mock.add_response(
        method="GET",
        url="http://localhost:8000/metrics",
        text=prometheus_text,
    )

    collector = MetricsCollector("http://localhost:8000")

    # Collect for very short duration with short interval
    snapshots = await collector.collect_over_time(duration=1, interval=0.3)

    # Should have collected multiple snapshots
    assert len(snapshots) >= 2
    for snapshot in snapshots:
        assert "vllm:throughput" in snapshot
        assert snapshot["vllm:throughput"] == 1000.0
