"""Tests for configuration models."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import BenchmarkConfig, ServerConfig


def test_server_config_defaults():
    """Test ServerConfig with default values."""
    config = ServerConfig()
    assert config.tensor_parallel_size == 1
    assert config.max_num_seqs == 128
    assert config.gpu_memory_utilization == 0.90
    assert config.enforce_eager is False
    assert config.enable_chunked_prefill is False
    assert config.max_model_len is None
    assert config.quantization is None


def test_server_config_valid_tensor_parallel_sizes():
    """Test ServerConfig accepts valid tensor parallel sizes."""
    for tp_size in [1, 2, 4, 8]:
        config = ServerConfig(tensor_parallel_size=tp_size)
        assert config.tensor_parallel_size == tp_size


def test_server_config_invalid_tensor_parallel_size():
    """Test ServerConfig rejects invalid tensor parallel sizes."""
    for invalid_tp in [0, 3, 5, 7, 16]:
        with pytest.raises(ValidationError):
            ServerConfig(tensor_parallel_size=invalid_tp)


def test_server_config_valid_gpu_memory_utilization():
    """Test ServerConfig accepts valid GPU memory utilization values."""
    for util in [0.1, 0.5, 0.85, 0.90, 0.99]:
        config = ServerConfig(gpu_memory_utilization=util)
        assert config.gpu_memory_utilization == util


def test_server_config_invalid_gpu_memory_utilization():
    """Test ServerConfig rejects invalid GPU memory utilization values."""
    for invalid_util in [0.0, 0.09, 1.0, 1.5]:
        with pytest.raises(ValidationError):
            ServerConfig(gpu_memory_utilization=invalid_util)


def test_server_config_serialization():
    """Test ServerConfig can be serialized and deserialized."""
    config = ServerConfig(
        tensor_parallel_size=4,
        max_num_seqs=256,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
    )

    # Serialize to dict
    config_dict = config.model_dump()
    assert config_dict["tensor_parallel_size"] == 4
    assert config_dict["max_num_seqs"] == 256

    # Deserialize from dict
    config2 = ServerConfig(**config_dict)
    assert config2.tensor_parallel_size == 4
    assert config2.max_num_seqs == 256
    assert config2.enforce_eager is True


def test_benchmark_config_defaults():
    """Test BenchmarkConfig with default values."""
    server_config = ServerConfig()
    config = BenchmarkConfig(model="test-model", server=server_config)

    assert config.model == "test-model"
    assert config.workload == "throughput"
    assert config.duration == 300
    assert config.warmup_duration == 60
    assert config.port == 8000


def test_benchmark_config_custom_values():
    """Test BenchmarkConfig with custom values."""
    server_config = ServerConfig(tensor_parallel_size=2)
    config = BenchmarkConfig(
        model="custom-model",
        server=server_config,
        workload="latency",
        duration=600,
        warmup_duration=120,
        port=9000,
    )

    assert config.model == "custom-model"
    assert config.workload == "latency"
    assert config.duration == 600
    assert config.warmup_duration == 120
    assert config.port == 9000
    assert config.server.tensor_parallel_size == 2
