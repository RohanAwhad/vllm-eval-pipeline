"""Tests for vLLM server lifecycle management."""
from __future__ import annotations

from src.config import ServerConfig
from src.server import VLLMServer


def test_vllm_server_build_command_minimal():
    """Test VLLMServer._build_command() with minimal config."""
    config = ServerConfig()
    server = VLLMServer(config, model="test-model", port=8000)

    cmd = server._build_command()

    assert "vllm" in cmd
    assert "serve" in cmd
    assert "test-model" in cmd
    assert "--port" in cmd
    assert "8000" in cmd
    assert "--tensor-parallel-size" in cmd
    assert "1" in cmd
    assert "--max-num-seqs" in cmd
    assert "128" in cmd
    assert "--gpu-memory-utilization" in cmd
    assert "0.9" in cmd


def test_vllm_server_build_command_with_flags():
    """Test VLLMServer._build_command() with optional flags."""
    config = ServerConfig(
        tensor_parallel_size=4,
        max_num_seqs=256,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        enable_chunked_prefill=True,
    )
    server = VLLMServer(config, model="test-model", port=9000)

    cmd = server._build_command()

    assert "--tensor-parallel-size" in cmd
    assert "4" in cmd
    assert "--max-num-seqs" in cmd
    assert "256" in cmd
    assert "--gpu-memory-utilization" in cmd
    assert "0.85" in cmd
    assert "--enforce-eager" in cmd
    assert "--enable-chunked-prefill" in cmd
    assert "--port" in cmd
    assert "9000" in cmd


def test_vllm_server_build_command_with_max_model_len():
    """Test VLLMServer._build_command() with max_model_len."""
    config = ServerConfig(max_model_len=4096)
    server = VLLMServer(config, model="test-model", port=8000)

    cmd = server._build_command()

    assert "--max-model-len" in cmd
    assert "4096" in cmd


def test_vllm_server_build_command_with_quantization():
    """Test VLLMServer._build_command() with quantization."""
    config = ServerConfig(quantization="awq")
    server = VLLMServer(config, model="test-model", port=8000)

    cmd = server._build_command()

    assert "--quantization" in cmd
    assert "awq" in cmd


def test_vllm_server_build_command_no_optional_flags():
    """Test VLLMServer._build_command() without optional flags."""
    config = ServerConfig(
        enforce_eager=False,
        enable_chunked_prefill=False,
        max_model_len=None,
        quantization=None,
    )
    server = VLLMServer(config, model="test-model", port=8000)

    cmd = server._build_command()

    assert "--enforce-eager" not in cmd
    assert "--enable-chunked-prefill" not in cmd
    assert "--max-model-len" not in cmd
    assert "--quantization" not in cmd


def test_vllm_server_initialization():
    """Test VLLMServer initialization."""
    config = ServerConfig(tensor_parallel_size=2)
    server = VLLMServer(config, model="my-model", port=9000)

    assert server.model == "my-model"
    assert server.port == 9000
    assert server.base_url == "http://localhost:9000"
    assert server.config.tensor_parallel_size == 2
    assert server.process is None


# Note: Actual server startup tests with subprocess mocking would be more complex
# and are deferred to integration tests. These tests verify the command building logic.
