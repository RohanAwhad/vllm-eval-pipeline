"""Workload profiles for vLLM benchmarking."""
from __future__ import annotations

import asyncio
import random
import time
from typing import Protocol, runtime_checkable

import httpx
from pydantic import BaseModel

from src.logging import get_logger

logger = get_logger(__name__)


class WorkloadResult(BaseModel):
    """Result from executing a workload profile.

    Attributes:
        request_count: Total number of requests sent.
        latencies_ms: Per-request end-to-end latencies in milliseconds.
        ttft_ms: Time-to-first-token values in milliseconds.
        tokens_generated: Number of tokens generated per request.
        errors: Number of failed requests.
    """

    request_count: int
    latencies_ms: list[float]
    ttft_ms: list[float]
    tokens_generated: list[int]
    errors: int


@runtime_checkable
class WorkloadProfile(Protocol):
    """Protocol for workload profiles."""

    name: str

    async def run(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        duration: int,
    ) -> WorkloadResult:
        """Execute the workload and return results.

        Args:
            client: Async HTTP client for making requests.
            base_url: Base URL of the vLLM server (e.g., 'http://localhost:8000').
            model: Model identifier.
            duration: Duration to run workload in seconds.

        Returns:
            WorkloadResult with collected metrics.
        """
        ...


def generate_random_prompt(min_words: int, max_words: int) -> str:
    """Generate random prompt text from a fixed vocabulary.

    Args:
        min_words: Minimum number of words.
        max_words: Maximum number of words.

    Returns:
        Random prompt string.
    """
    # Fixed vocabulary for generating synthetic prompts
    words = [
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        "neural",
        "network",
        "transformer",
        "model",
        "attention",
        "mechanism",
        "language",
        "processing",
        "inference",
        "optimization",
        "performance",
        "benchmark",
        "throughput",
        "latency",
        "context",
        "token",
        "generate",
        "complete",
        "predict",
        "evaluate",
        "compute",
        "efficient",
    ]

    num_words = random.randint(min_words, max_words)
    return " ".join(random.choice(words) for _ in range(num_words))


class ThroughputWorkload:
    """High-concurrency workload for measuring maximum throughput.

    Attributes:
        name: Workload profile name.
        concurrency: Number of concurrent requests.
    """

    name: str = "throughput"

    def __init__(self, concurrency: int = 64):
        """Initialize throughput workload.

        Args:
            concurrency: Number of concurrent requests to maintain.
        """
        self.concurrency = concurrency

    async def run(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        duration: int,
    ) -> WorkloadResult:
        """Execute high-concurrency throughput workload.

        Args:
            client: Async HTTP client.
            base_url: Server base URL.
            model: Model identifier.
            duration: Duration in seconds.

        Returns:
            WorkloadResult with collected metrics.
        """
        logger.info(
            "workload_started",
            workload="throughput",
            concurrency=self.concurrency,
            duration=duration,
        )

        latencies: list[float] = []
        ttfts: list[float] = []
        tokens: list[int] = []
        errors = 0
        semaphore = asyncio.Semaphore(self.concurrency)

        start_time = time.time()
        end_time = start_time + duration

        async def send_request() -> None:
            """Send a single request and record metrics."""
            nonlocal errors
            async with semaphore:
                # Generate random prompt (50-200 words ≈ 70-280 tokens at ~1.4 tokens/word)
                prompt = generate_random_prompt(50, 200)

                request_start = time.time()
                try:
                    response = await client.post(
                        f"{base_url}/v1/completions",
                        json={
                            "model": model,
                            "prompt": prompt,
                            "max_tokens": 100,
                            "temperature": 0.8,
                        },
                        timeout=60.0,
                    )
                    response.raise_for_status()
                    request_end = time.time()

                    # Parse response
                    data = response.json()
                    latency_ms = (request_end - request_start) * 1000

                    # Extract metrics
                    usage = data.get("usage", {})
                    completion_tokens = usage.get("completion_tokens", 0)

                    latencies.append(latency_ms)
                    tokens.append(completion_tokens)

                    # TTFT is not directly available in completions API
                    # For now, we'll estimate it as latency / num_tokens * first_token
                    # In a real scenario, we'd use streaming API for accurate TTFT
                    if completion_tokens > 0:
                        estimated_ttft = latency_ms / completion_tokens
                        ttfts.append(estimated_ttft)
                    else:
                        ttfts.append(latency_ms)

                except Exception as e:
                    errors += 1
                    logger.debug("request_failed", error=str(e))

        # Launch requests continuously until duration expires
        tasks = []
        while time.time() < end_time:
            task = asyncio.create_task(send_request())
            tasks.append(task)

            # Small sleep to prevent tight loop
            await asyncio.sleep(0.01)

        # Wait for all tasks to complete
        await asyncio.gather(*tasks, return_exceptions=True)

        result = WorkloadResult(
            request_count=len(latencies) + errors,
            latencies_ms=latencies,
            ttft_ms=ttfts,
            tokens_generated=tokens,
            errors=errors,
        )

        logger.info(
            "workload_completed",
            workload="throughput",
            requests=result.request_count,
            errors=errors,
        )

        return result


class LatencyWorkload:
    """Low-concurrency workload for measuring latency distribution.

    Attributes:
        name: Workload profile name.
        concurrency: Number of concurrent requests (low for accurate timing).
    """

    name: str = "latency"

    def __init__(self, concurrency: int = 1):
        """Initialize latency workload.

        Args:
            concurrency: Number of concurrent requests (default 1 for sequential).
        """
        self.concurrency = concurrency

    async def run(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        duration: int,
    ) -> WorkloadResult:
        """Execute low-concurrency latency workload.

        Args:
            client: Async HTTP client.
            base_url: Server base URL.
            model: Model identifier.
            duration: Duration in seconds.

        Returns:
            WorkloadResult with collected metrics.
        """
        logger.info(
            "workload_started",
            workload="latency",
            concurrency=self.concurrency,
            duration=duration,
        )

        latencies: list[float] = []
        ttfts: list[float] = []
        tokens: list[int] = []
        errors = 0
        semaphore = asyncio.Semaphore(self.concurrency)

        start_time = time.time()
        end_time = start_time + duration

        async def send_request() -> None:
            """Send a single request and record metrics."""
            nonlocal errors
            async with semaphore:
                # Generate shorter prompts for latency testing (20-50 words)
                prompt = generate_random_prompt(20, 50)

                request_start = time.time()
                try:
                    response = await client.post(
                        f"{base_url}/v1/completions",
                        json={
                            "model": model,
                            "prompt": prompt,
                            "max_tokens": 50,
                            "temperature": 0.8,
                        },
                        timeout=30.0,
                    )
                    response.raise_for_status()
                    request_end = time.time()

                    # Parse response
                    data = response.json()
                    latency_ms = (request_end - request_start) * 1000

                    # Extract metrics
                    usage = data.get("usage", {})
                    completion_tokens = usage.get("completion_tokens", 0)

                    latencies.append(latency_ms)
                    tokens.append(completion_tokens)

                    # Estimate TTFT
                    if completion_tokens > 0:
                        estimated_ttft = latency_ms / completion_tokens
                        ttfts.append(estimated_ttft)
                    else:
                        ttfts.append(latency_ms)

                except Exception as e:
                    errors += 1
                    logger.debug("request_failed", error=str(e))

        # Launch requests sequentially or with low concurrency
        tasks = []
        while time.time() < end_time:
            task = asyncio.create_task(send_request())
            tasks.append(task)

            # Wait a bit between requests for sequential behavior
            await asyncio.sleep(0.1)

        # Wait for all tasks to complete
        await asyncio.gather(*tasks, return_exceptions=True)

        result = WorkloadResult(
            request_count=len(latencies) + errors,
            latencies_ms=latencies,
            ttft_ms=ttfts,
            tokens_generated=tokens,
            errors=errors,
        )

        logger.info(
            "workload_completed",
            workload="latency",
            requests=result.request_count,
            errors=errors,
        )

        return result


class MixedWorkload:
    """Mixed workload with varying concurrency and Poisson-like arrival pattern.

    Attributes:
        name: Workload profile name.
        request_rate: Target request rate (requests per second).
    """

    name: str = "mixed"

    def __init__(self, request_rate: int = 10):
        """Initialize mixed workload.

        Args:
            request_rate: Target requests per second.
        """
        self.request_rate = request_rate

    async def run(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        duration: int,
    ) -> WorkloadResult:
        """Execute mixed workload with Poisson arrival pattern.

        Args:
            client: Async HTTP client.
            base_url: Server base URL.
            model: Model identifier.
            duration: Duration in seconds.

        Returns:
            WorkloadResult with collected metrics.
        """
        logger.info(
            "workload_started",
            workload="mixed",
            request_rate=self.request_rate,
            duration=duration,
        )

        latencies: list[float] = []
        ttfts: list[float] = []
        tokens: list[int] = []
        errors = 0

        start_time = time.time()
        end_time = start_time + duration

        async def send_request(prompt_length: tuple[int, int], max_tokens: int) -> None:
            """Send a single request with specified parameters."""
            nonlocal errors
            prompt = generate_random_prompt(*prompt_length)

            request_start = time.time()
            try:
                response = await client.post(
                    f"{base_url}/v1/completions",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "max_tokens": max_tokens,
                        "temperature": 0.8,
                    },
                    timeout=60.0,
                )
                response.raise_for_status()
                request_end = time.time()

                # Parse response
                data = response.json()
                latency_ms = (request_end - request_start) * 1000

                # Extract metrics
                usage = data.get("usage", {})
                completion_tokens = usage.get("completion_tokens", 0)

                latencies.append(latency_ms)
                tokens.append(completion_tokens)

                # Estimate TTFT
                if completion_tokens > 0:
                    estimated_ttft = latency_ms / completion_tokens
                    ttfts.append(estimated_ttft)
                else:
                    ttfts.append(latency_ms)

            except Exception as e:
                errors += 1
                logger.debug("request_failed", error=str(e))

        # Generate requests with Poisson arrival pattern
        tasks = []
        avg_inter_arrival = 1.0 / self.request_rate

        while time.time() < end_time:
            # Mix of short and long prompts
            if random.random() < 0.5:
                # Short prompt
                prompt_length = (20, 50)
                max_tokens = 50
            else:
                # Long prompt
                prompt_length = (100, 300)
                max_tokens = 150

            task = asyncio.create_task(send_request(prompt_length, max_tokens))
            tasks.append(task)

            # Poisson arrival: exponentially distributed inter-arrival times
            inter_arrival = random.expovariate(1.0 / avg_inter_arrival)
            await asyncio.sleep(inter_arrival)

        # Wait for all tasks to complete
        await asyncio.gather(*tasks, return_exceptions=True)

        result = WorkloadResult(
            request_count=len(latencies) + errors,
            latencies_ms=latencies,
            ttft_ms=ttfts,
            tokens_generated=tokens,
            errors=errors,
        )

        logger.info(
            "workload_completed",
            workload="mixed",
            requests=result.request_count,
            errors=errors,
        )

        return result


class LongContextWorkload:
    """Long-context workload for testing KV cache management.

    Attributes:
        name: Workload profile name.
        concurrency: Number of concurrent requests (low for long contexts).
        prompt_length: Range of prompt lengths in words.
    """

    name: str = "long-context"

    def __init__(self, concurrency: int = 2, prompt_length: tuple[int, int] = (1400, 5700)):
        """Initialize long-context workload.

        Args:
            concurrency: Number of concurrent requests.
            prompt_length: Range of prompt lengths in words (default: 2000-8000 tokens).
        """
        self.concurrency = concurrency
        self.prompt_length = prompt_length

    async def run(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        duration: int,
    ) -> WorkloadResult:
        """Execute long-context workload.

        Args:
            client: Async HTTP client.
            base_url: Server base URL.
            model: Model identifier.
            duration: Duration in seconds.

        Returns:
            WorkloadResult with collected metrics.
        """
        logger.info(
            "workload_started",
            workload="long-context",
            concurrency=self.concurrency,
            prompt_length=self.prompt_length,
            duration=duration,
        )

        latencies: list[float] = []
        ttfts: list[float] = []
        tokens: list[int] = []
        errors = 0
        semaphore = asyncio.Semaphore(self.concurrency)

        start_time = time.time()
        end_time = start_time + duration

        async def send_request() -> None:
            """Send a single long-context request."""
            nonlocal errors
            async with semaphore:
                # Generate long prompt
                prompt = generate_random_prompt(*self.prompt_length)

                request_start = time.time()
                try:
                    response = await client.post(
                        f"{base_url}/v1/completions",
                        json={
                            "model": model,
                            "prompt": prompt,
                            "max_tokens": 200,
                            "temperature": 0.8,
                        },
                        timeout=120.0,  # Longer timeout for long contexts
                    )
                    response.raise_for_status()
                    request_end = time.time()

                    # Parse response
                    data = response.json()
                    latency_ms = (request_end - request_start) * 1000

                    # Extract metrics
                    usage = data.get("usage", {})
                    completion_tokens = usage.get("completion_tokens", 0)

                    latencies.append(latency_ms)
                    tokens.append(completion_tokens)

                    # Estimate TTFT
                    if completion_tokens > 0:
                        estimated_ttft = latency_ms / completion_tokens
                        ttfts.append(estimated_ttft)
                    else:
                        ttfts.append(latency_ms)

                except Exception as e:
                    errors += 1
                    logger.debug("request_failed", error=str(e))

        # Launch requests with controlled concurrency
        tasks = []
        while time.time() < end_time:
            task = asyncio.create_task(send_request())
            tasks.append(task)

            # Slower request rate for long contexts
            await asyncio.sleep(0.5)

        # Wait for all tasks to complete
        await asyncio.gather(*tasks, return_exceptions=True)

        result = WorkloadResult(
            request_count=len(latencies) + errors,
            latencies_ms=latencies,
            ttft_ms=ttfts,
            tokens_generated=tokens,
            errors=errors,
        )

        logger.info(
            "workload_completed",
            workload="long-context",
            requests=result.request_count,
            errors=errors,
        )

        return result
