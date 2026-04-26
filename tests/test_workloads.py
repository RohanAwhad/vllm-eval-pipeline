"""Tests for GuideLLM workload profiles."""
from __future__ import annotations

import pytest

from src.workloads import WorkloadConfig, WORKLOAD_REGISTRY, get_workload_config, list_workloads


def test_workload_registry_has_all_profiles():
    """Verify all expected workloads exist in the registry."""
    expected = {"throughput", "latency", "mixed", "long-context", "sweep"}
    assert set(WORKLOAD_REGISTRY) == expected


def test_get_workload_config_throughput():
    """Verify throughput config has correct profile and data."""
    cfg = get_workload_config("throughput")
    assert cfg.profile == "throughput"
    assert "prompt_tokens=200" in cfg.data
    assert "output_tokens=100" in cfg.data


def test_get_workload_config_latency():
    """Verify latency maps to synchronous profile."""
    cfg = get_workload_config("latency")
    assert cfg.profile == "synchronous"
    assert "prompt_tokens=50" in cfg.data
    assert "output_tokens=50" in cfg.data


def test_get_workload_config_mixed():
    """Verify mixed maps to poisson with a rate."""
    cfg = get_workload_config("mixed")
    assert cfg.profile == "poisson"
    assert cfg.rate == [10.0]
    assert "prompt_tokens=256" in cfg.data


def test_get_workload_config_long_context():
    """Verify long-context config uses synchronous with large prompts."""
    cfg = get_workload_config("long-context")
    assert cfg.profile == "synchronous"
    assert "prompt_tokens=2000" in cfg.data
    assert "output_tokens=200" in cfg.data


def test_get_workload_config_sweep():
    """Verify sweep config uses sweep profile."""
    cfg = get_workload_config("sweep")
    assert cfg.profile == "sweep"
    assert "prompt_tokens=256" in cfg.data


def test_get_workload_config_unknown():
    """Verify ValueError is raised for an unknown workload name."""
    with pytest.raises(ValueError, match="Unknown workload"):
        get_workload_config("nonexistent")


def test_get_workload_config_with_overrides():
    """Verify field overrides are applied correctly."""
    cfg = get_workload_config("throughput", data="prompt_tokens=500,output_tokens=250")
    assert cfg.profile == "throughput"
    assert cfg.data == "prompt_tokens=500,output_tokens=250"


def test_list_workloads():
    """Verify list_workloads returns all registered names."""
    names = list_workloads()
    assert sorted(names) == ["latency", "long-context", "mixed", "sweep", "throughput"]


def test_workload_config_model():
    """Verify WorkloadConfig can be created with explicit fields."""
    cfg = WorkloadConfig(profile="constant", data="prompt_tokens=100,output_tokens=50")
    assert cfg.profile == "constant"
    assert cfg.data == "prompt_tokens=100,output_tokens=50"
    assert cfg.rate is None
    assert cfg.detect_saturation is True
