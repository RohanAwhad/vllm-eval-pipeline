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

        Uses a worker pool: `concurrency` workers each loop sending requests
        until the duration expires. No task queue buildup.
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
        lock = asyncio.Lock()

        end_time = time.time() + duration

        async def worker() -> None:
            nonlocal errors
            while time.time() < end_time:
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

                    data = response.json()
                    latency_ms = (request_end - request_start) * 1000
                    usage = data.get("usage", {})
                    completion_tokens = usage.get("completion_tokens", 0)

                    async with lock:
                        latencies.append(latency_ms)
                        tokens.append(completion_tokens)
                        if completion_tokens > 0:
                            ttfts.append(latency_ms / completion_tokens)
                        else:
                            ttfts.append(latency_ms)

                except Exception as e:
                    async with lock:
                        errors += 1
                    logger.debug("request_failed", error=str(e))

        workers = [asyncio.create_task(worker()) for _ in range(self.concurrency)]
        await asyncio.gather(*workers, return_exceptions=True)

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

        Uses a worker pool with low concurrency for accurate timing.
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
        lock = asyncio.Lock()

        end_time = time.time() + duration

        async def worker() -> None:
            nonlocal errors
            while time.time() < end_time:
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

                    data = response.json()
                    latency_ms = (request_end - request_start) * 1000
                    usage = data.get("usage", {})
                    completion_tokens = usage.get("completion_tokens", 0)

                    async with lock:
                        latencies.append(latency_ms)
                        tokens.append(completion_tokens)
                        if completion_tokens > 0:
                            ttfts.append(latency_ms / completion_tokens)
                        else:
                            ttfts.append(latency_ms)

                except Exception as e:
                    async with lock:
                        errors += 1
                    logger.debug("request_failed", error=str(e))

        workers = [asyncio.create_task(worker()) for _ in range(self.concurrency)]
        await asyncio.gather(*workers, return_exceptions=True)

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

        Fires requests at the target rate with exponential inter-arrival times.
        A semaphore caps in-flight requests to prevent unbounded buildup.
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
        lock = asyncio.Lock()
        semaphore = asyncio.Semaphore(self.request_rate * 4)

        end_time = time.time() + duration

        async def send_request(prompt_length: tuple[int, int], max_tokens: int) -> None:
            nonlocal errors
            async with semaphore:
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

                    data = response.json()
                    latency_ms = (request_end - request_start) * 1000
                    usage = data.get("usage", {})
                    completion_tokens = usage.get("completion_tokens", 0)

                    async with lock:
                        latencies.append(latency_ms)
                        tokens.append(completion_tokens)
                        if completion_tokens > 0:
                            ttfts.append(latency_ms / completion_tokens)
                        else:
                            ttfts.append(latency_ms)

                except Exception as e:
                    async with lock:
                        errors += 1
                    logger.debug("request_failed", error=str(e))

        tasks: list[asyncio.Task] = []
        avg_inter_arrival = 1.0 / self.request_rate

        while time.time() < end_time:
            if random.random() < 0.5:
                prompt_length = (20, 50)
                max_tokens = 50
            else:
                prompt_length = (100, 300)
                max_tokens = 150

            tasks.append(asyncio.create_task(send_request(prompt_length, max_tokens)))
            inter_arrival = random.expovariate(1.0 / avg_inter_arrival)
            await asyncio.sleep(inter_arrival)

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

        Uses a worker pool with low concurrency to test KV cache under pressure.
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
        lock = asyncio.Lock()

        end_time = time.time() + duration

        async def worker() -> None:
            nonlocal errors
            while time.time() < end_time:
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
                        timeout=120.0,
                    )
                    response.raise_for_status()
                    request_end = time.time()

                    data = response.json()
                    latency_ms = (request_end - request_start) * 1000
                    usage = data.get("usage", {})
                    completion_tokens = usage.get("completion_tokens", 0)

                    async with lock:
                        latencies.append(latency_ms)
                        tokens.append(completion_tokens)
                        if completion_tokens > 0:
                            ttfts.append(latency_ms / completion_tokens)
                        else:
                            ttfts.append(latency_ms)

                except Exception as e:
                    async with lock:
                        errors += 1
                    logger.debug("request_failed", error=str(e))

        workers = [asyncio.create_task(worker()) for _ in range(self.concurrency)]
        await asyncio.gather(*workers, return_exceptions=True)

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
