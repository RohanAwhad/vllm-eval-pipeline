"""Pydantic configuration models for benchmark orchestration."""
from __future__ import annotations

from pydantic import BaseModel, field_validator


class ServerConfig(BaseModel):
    """vLLM server configuration parameters.

    Attributes:
        tensor_parallel_size: Number of GPUs for tensor parallelism (must be 1, 2, 4, or 8).
        max_num_seqs: Maximum number of sequences to process in parallel.
        gpu_memory_utilization: Fraction of GPU memory to use (0.1-0.99).
        enforce_eager: If True, disable CUDA graphs for debugging.
        enable_chunked_prefill: If True, enable chunked prefill for better batching.
        max_model_len: Maximum model context length (None for model default).
        quantization: Quantization method to use (None for no quantization).
    """

    tensor_parallel_size: int = 1
    max_num_seqs: int = 128
    gpu_memory_utilization: float = 0.90
    enforce_eager: bool = False
    enable_chunked_prefill: bool = False
    max_model_len: int | None = None
    quantization: str | None = None

    @field_validator("tensor_parallel_size")
    @classmethod
    def validate_tensor_parallel_size(cls, v: int) -> int:
        """Validate tensor_parallel_size is a valid power of 2."""
        if v not in {1, 2, 4, 8}:
            raise ValueError(f"tensor_parallel_size must be 1, 2, 4, or 8, got {v}")
        return v

    @field_validator("gpu_memory_utilization")
    @classmethod
    def validate_gpu_memory_utilization(cls, v: float) -> float:
        """Validate gpu_memory_utilization is in valid range."""
        if not 0.1 <= v <= 0.99:
            raise ValueError(f"gpu_memory_utilization must be between 0.1 and 0.99, got {v}")
        return v


class BenchmarkConfig(BaseModel):
    """Overall benchmark configuration.

    Attributes:
        model: HuggingFace model ID or path.
        server: vLLM server configuration.
        workload: Workload profile name (e.g., 'throughput', 'latency').
        duration: Measurement phase duration in seconds.
        warmup_duration: Warmup phase duration in seconds.
        port: Server port number.
    """

    model: str
    server: ServerConfig
    workload: str = "throughput"
    duration: int = 300
    warmup_duration: int = 60
    port: int = 8000
    profile: str | None = None
    data: str | None = None
    detect_saturation: bool = True
    rate: list[float] | None = None
    output_formats: list[str] = ["json"]
    guidellm_output_dir: str | None = None
