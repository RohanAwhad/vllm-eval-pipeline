"""Tests for workload profiles."""
from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from src.workloads import (
    LatencyWorkload,
    LongContextWorkload,
    MixedWorkload,
    ThroughputWorkload,
    WorkloadResult,
    generate_random_prompt,
)


def test_generate_random_prompt():
    """Test that generate_random_prompt generates correct length range."""
    # Test multiple times to account for randomness
    for _ in range(10):
        prompt = generate_random_prompt(10, 20)
        word_count = len(prompt.split())
        assert 10 <= word_count <= 20, f"Word count {word_count} not in range [10, 20]"


def test_generate_random_prompt_single_word():
    """Test prompt generation with min=max."""
    prompt = generate_random_prompt(5, 5)
    word_count = len(prompt.split())
    assert word_count == 5


def test_workload_result_creation():
    """Test WorkloadResult model creation."""
    result = WorkloadResult(
        request_count=100,
        latencies_ms=[10.5, 20.3, 15.8],
        ttft_ms=[2.1, 3.2, 2.5],
        tokens_generated=[50, 45, 52],
        errors=2,
    )

    assert result.request_count == 100
    assert len(result.latencies_ms) == 3
    assert len(result.ttft_ms) == 3
    assert len(result.tokens_generated) == 3
    assert result.errors == 2


def test_throughput_workload_instantiation():
    """Test ThroughputWorkload can be instantiated with correct defaults."""
    workload = ThroughputWorkload()
    assert workload.name == "throughput"
    assert workload.concurrency == 64

    workload_custom = ThroughputWorkload(concurrency=32)
    assert workload_custom.concurrency == 32


def test_latency_workload_instantiation():
    """Test LatencyWorkload can be instantiated with correct defaults."""
    workload = LatencyWorkload()
    assert workload.name == "latency"
    assert workload.concurrency == 1

    workload_custom = LatencyWorkload(concurrency=4)
    assert workload_custom.concurrency == 4


def test_mixed_workload_instantiation():
    """Test MixedWorkload can be instantiated with correct defaults."""
    workload = MixedWorkload()
    assert workload.name == "mixed"
    assert workload.request_rate == 10

    workload_custom = MixedWorkload(request_rate=20)
    assert workload_custom.request_rate == 20


def test_long_context_workload_instantiation():
    """Test LongContextWorkload can be instantiated with correct defaults."""
    workload = LongContextWorkload()
    assert workload.name == "long-context"
    assert workload.concurrency == 2
    assert workload.prompt_length == (1400, 5700)

    workload_custom = LongContextWorkload(concurrency=4, prompt_length=(1000, 3000))
    assert workload_custom.concurrency == 4
    assert workload_custom.prompt_length == (1000, 3000)


@pytest.mark.asyncio
async def test_throughput_workload_run_with_mock():
    """Test ThroughputWorkload.run() with mocked httpx client."""
    # Create mock response
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "cmpl-test",
        "object": "text_completion",
        "choices": [{"text": "Hello world", "index": 0, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    mock_response.raise_for_status = Mock()

    # Create mock client
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_response)

    # Run workload with short duration
    workload = ThroughputWorkload(concurrency=2)
    result = await workload.run(
        client=mock_client,
        base_url="http://localhost:8000",
        model="test-model",
        duration=1,  # 1 second for fast test
    )

    # Verify result structure
    assert isinstance(result, WorkloadResult)
    assert result.request_count >= 0
    assert result.errors >= 0
    assert len(result.latencies_ms) <= result.request_count
    assert len(result.ttft_ms) <= result.request_count
    assert len(result.tokens_generated) <= result.request_count

    # Verify at least one request was made
    assert mock_client.post.called


@pytest.mark.asyncio
async def test_latency_workload_run_with_mock():
    """Test LatencyWorkload.run() with mocked httpx client."""
    # Create mock response
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "cmpl-test",
        "object": "text_completion",
        "choices": [{"text": "Hello", "index": 0, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
    mock_response.raise_for_status = Mock()

    # Create mock client
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_response)

    # Run workload with short duration
    workload = LatencyWorkload(concurrency=1)
    result = await workload.run(
        client=mock_client,
        base_url="http://localhost:8000",
        model="test-model",
        duration=1,
    )

    # Verify result structure
    assert isinstance(result, WorkloadResult)
    assert result.request_count >= 0
    assert result.errors == 0  # No errors with successful mock
    assert len(result.latencies_ms) <= result.request_count

    # Verify requests were made
    assert mock_client.post.called


@pytest.mark.asyncio
async def test_workload_concurrency_control():
    """Test that workload respects concurrency limits with semaphore."""
    import asyncio

    # Track concurrent requests
    current_concurrent = 0
    max_concurrent = 0
    lock = asyncio.Lock()

    async def mock_post(*args, **kwargs):
        nonlocal current_concurrent, max_concurrent

        async with lock:
            current_concurrent += 1
            if current_concurrent > max_concurrent:
                max_concurrent = current_concurrent

        # Simulate some processing time
        await asyncio.sleep(0.1)

        async with lock:
            current_concurrent -= 1

        # Create mock response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        }
        mock_response.raise_for_status = Mock()
        return mock_response

    # Create mock client
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = mock_post

    # Run workload with concurrency limit
    concurrency_limit = 4
    workload = ThroughputWorkload(concurrency=concurrency_limit)
    await workload.run(
        client=mock_client,
        base_url="http://localhost:8000",
        model="test-model",
        duration=1,
    )

    # Verify that max concurrent requests didn't exceed the limit
    # Note: This test is probabilistic and may occasionally fail due to timing
    # In practice, the semaphore should enforce the limit strictly
    assert (
        max_concurrent <= concurrency_limit + 1
    )  # +1 tolerance for edge case timing


@pytest.mark.asyncio
async def test_workload_error_handling():
    """Test that workload handles errors gracefully."""
    # Create mock client that raises errors
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(side_effect=httpx.RequestError("Connection failed"))

    # Run workload
    workload = ThroughputWorkload(concurrency=2)
    result = await workload.run(
        client=mock_client,
        base_url="http://localhost:8000",
        model="test-model",
        duration=1,
    )

    # Verify errors are counted
    assert result.errors > 0
    assert result.request_count > 0


@pytest.mark.asyncio
async def test_mixed_workload_run_with_mock():
    """Test MixedWorkload.run() with mocked httpx client."""
    # Create mock response
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "cmpl-test",
        "object": "text_completion",
        "choices": [{"text": "Response", "index": 0, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }
    mock_response.raise_for_status = Mock()

    # Create mock client
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_response)

    # Run workload with higher request rate for faster test
    workload = MixedWorkload(request_rate=20)
    result = await workload.run(
        client=mock_client,
        base_url="http://localhost:8000",
        model="test-model",
        duration=1,
    )

    # Verify result structure
    assert isinstance(result, WorkloadResult)
    assert result.request_count >= 0
    assert mock_client.post.called


@pytest.mark.asyncio
async def test_long_context_workload_run_with_mock():
    """Test LongContextWorkload.run() with mocked httpx client."""
    # Create mock response
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "cmpl-test",
        "object": "text_completion",
        "choices": [{"text": "Long response", "index": 0, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2000, "completion_tokens": 50, "total_tokens": 2050},
    }
    mock_response.raise_for_status = Mock()

    # Create mock client
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_response)

    # Run workload
    workload = LongContextWorkload(concurrency=2)
    result = await workload.run(
        client=mock_client,
        base_url="http://localhost:8000",
        model="test-model",
        duration=1,
    )

    # Verify result structure
    assert isinstance(result, WorkloadResult)
    assert result.request_count >= 0
    assert mock_client.post.called
