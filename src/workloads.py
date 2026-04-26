"""GuideLLM-based workload profiles for vLLM benchmarking."""
from __future__ import annotations

from pydantic import BaseModel

from src.logging import get_logger

logger = get_logger(__name__)


class WorkloadConfig(BaseModel):
    """GuideLLM configuration for a single workload profile."""

    profile: str
    data: str
    rate: list[float] | None = None
    detect_saturation: bool = True


WORKLOAD_REGISTRY: dict[str, WorkloadConfig] = {
    "throughput": WorkloadConfig(
        profile="throughput",
        data="prompt_tokens=200,output_tokens=100",
        rate=[64.0],
    ),
    "latency": WorkloadConfig(
        profile="synchronous",
        data="prompt_tokens=50,output_tokens=50",
    ),
    "mixed": WorkloadConfig(
        profile="poisson",
        data="prompt_tokens=256,output_tokens=128",
        rate=[10.0],
    ),
    "long-context": WorkloadConfig(
        profile="synchronous",
        data="prompt_tokens=2000,output_tokens=200",
    ),
    "sweep": WorkloadConfig(
        profile="sweep",
        data="prompt_tokens=256,output_tokens=128",
    ),
}


def get_workload_config(name: str, **overrides: object) -> WorkloadConfig:
    """Return a WorkloadConfig for the given workload name, applying any field overrides."""
    if name not in WORKLOAD_REGISTRY:
        available = ", ".join(sorted(WORKLOAD_REGISTRY))
        raise ValueError(f"Unknown workload {name!r}. Available: {available}")

    base = WORKLOAD_REGISTRY[name]
    config = base.model_copy(update=overrides)

    logger.info("workload_config_resolved", workload=name, profile=config.profile)
    return config


def list_workloads() -> list[str]:
    """Return available workload names."""
    return list(WORKLOAD_REGISTRY)
