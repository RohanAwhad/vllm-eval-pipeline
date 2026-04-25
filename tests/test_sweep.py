"""Tests for parameter sweep functionality."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.sweep import ParameterSweep, SweepConfig


class TestParameterSweep:
    """Tests for ParameterSweep class."""

    def test_grid_generation_simple(self):
        """Test grid generation with simple 2x2 grid."""
        param_grid = {"tensor_parallel_size": [1, 2], "max_num_seqs": [32, 64]}

        sweep = ParameterSweep(param_grid, "throughput")
        configs = list(sweep.generate_configs())

        # Should generate 2 * 2 = 4 configs
        assert len(configs) == 4

        # Verify all combinations present
        expected = [
            {"tensor_parallel_size": 1, "max_num_seqs": 32},
            {"tensor_parallel_size": 1, "max_num_seqs": 64},
            {"tensor_parallel_size": 2, "max_num_seqs": 32},
            {"tensor_parallel_size": 2, "max_num_seqs": 64},
        ]

        # Check all expected configs are present (order may vary)
        for exp in expected:
            assert exp in configs

    def test_grid_generation_three_params(self):
        """Test grid generation with three parameters."""
        param_grid = {
            "tensor_parallel_size": [1, 2],
            "max_num_seqs": [32, 64],
            "gpu_memory_utilization": [0.85, 0.90],
        }

        sweep = ParameterSweep(param_grid, "throughput")
        configs = list(sweep.generate_configs())

        # Should generate 2 * 2 * 2 = 8 configs
        assert len(configs) == 8

        # All configs should have all three parameters
        for config in configs:
            assert "tensor_parallel_size" in config
            assert "max_num_seqs" in config
            assert "gpu_memory_utilization" in config

    def test_grid_generation_single_value(self):
        """Test grid generation with single-valued parameters."""
        param_grid = {"tensor_parallel_size": [1], "max_num_seqs": [32, 64, 128]}

        sweep = ParameterSweep(param_grid, "latency")
        configs = list(sweep.generate_configs())

        # Should generate 1 * 3 = 3 configs
        assert len(configs) == 3

        # All configs should have tensor_parallel_size = 1
        for config in configs:
            assert config["tensor_parallel_size"] == 1

    def test_config_hashing_deterministic(self):
        """Test that config hashing is deterministic."""
        param_grid = {"tensor_parallel_size": [1, 2], "max_num_seqs": [32, 64]}
        sweep = ParameterSweep(param_grid, "throughput")

        config1 = {"tensor_parallel_size": 1, "max_num_seqs": 32}
        config2 = {"tensor_parallel_size": 1, "max_num_seqs": 32}

        hash1 = sweep.config_hash(config1)
        hash2 = sweep.config_hash(config2)

        assert hash1 == hash2

    def test_config_hashing_different(self):
        """Test that different configs produce different hashes."""
        param_grid = {"tensor_parallel_size": [1, 2], "max_num_seqs": [32, 64]}
        sweep = ParameterSweep(param_grid, "throughput")

        config1 = {"tensor_parallel_size": 1, "max_num_seqs": 32}
        config2 = {"tensor_parallel_size": 2, "max_num_seqs": 64}

        hash1 = sweep.config_hash(config1)
        hash2 = sweep.config_hash(config2)

        assert hash1 != hash2

    def test_config_hashing_key_order_independent(self):
        """Test that config hash is independent of key order."""
        param_grid = {"tensor_parallel_size": [1, 2], "max_num_seqs": [32, 64]}
        sweep = ParameterSweep(param_grid, "throughput")

        # Different key ordering
        config1 = {"tensor_parallel_size": 1, "max_num_seqs": 32}
        config2 = {"max_num_seqs": 32, "tensor_parallel_size": 1}

        hash1 = sweep.config_hash(config1)
        hash2 = sweep.config_hash(config2)

        assert hash1 == hash2

    def test_config_hash_length(self):
        """Test that config hash is 8 characters."""
        param_grid = {"tensor_parallel_size": [1]}
        sweep = ParameterSweep(param_grid, "throughput")

        config = {"tensor_parallel_size": 1}
        config_hash = sweep.config_hash(config)

        assert len(config_hash) == 8

    def test_random_sampling(self):
        """Test random sampling from parameter grid."""
        param_grid = {
            "tensor_parallel_size": [1, 2, 4],
            "max_num_seqs": [32, 64, 128],
        }
        sweep = ParameterSweep(param_grid, "throughput")

        # Sample 5 configs from 3*3=9 total
        samples = sweep.random_sample(5)

        assert len(samples) == 5

        # All samples should be valid configs
        all_configs = list(sweep.generate_configs())
        for sample in samples:
            assert sample in all_configs

    def test_random_sampling_exceeds_total(self):
        """Test random sampling when n > total configs."""
        param_grid = {"tensor_parallel_size": [1, 2], "max_num_seqs": [32, 64]}
        sweep = ParameterSweep(param_grid, "throughput")

        # Request 10 samples but only 4 exist
        samples = sweep.random_sample(10)

        # Should return all 4 configs
        assert len(samples) == 4

    def test_random_sampling_no_duplicates(self):
        """Test that random sampling doesn't produce duplicates."""
        param_grid = {
            "tensor_parallel_size": [1, 2, 4],
            "max_num_seqs": [32, 64, 128],
        }
        sweep = ParameterSweep(param_grid, "throughput")

        samples = sweep.random_sample(9)

        # Convert to JSON strings for comparison
        sample_strs = [json.dumps(s, sort_keys=True) for s in samples]
        assert len(sample_strs) == len(set(sample_strs))

    def test_is_completed_no_results_dir(self):
        """Test is_completed when results directory doesn't exist."""
        param_grid = {"tensor_parallel_size": [1]}
        sweep = ParameterSweep(param_grid, "throughput")

        config = {"tensor_parallel_size": 1}
        results_dir = Path("/nonexistent/path")

        assert not sweep.is_completed(config, results_dir)

    def test_is_completed_with_existing_result(self, tmp_path):
        """Test is_completed when result file exists."""
        param_grid = {"tensor_parallel_size": [1]}
        sweep = ParameterSweep(param_grid, "throughput")

        config = {"tensor_parallel_size": 1}
        config_hash = sweep.config_hash(config)

        # Create a dummy result file
        results_dir = tmp_path / "results"
        workload_dir = results_dir / "2026-04-25" / "throughput"
        workload_dir.mkdir(parents=True)

        result_file = workload_dir / f"{config_hash}.json"
        result_file.write_text("{}")

        assert sweep.is_completed(config, results_dir)

    def test_is_completed_with_missing_result(self, tmp_path):
        """Test is_completed when result file doesn't exist."""
        param_grid = {"tensor_parallel_size": [1]}
        sweep = ParameterSweep(param_grid, "throughput")

        config = {"tensor_parallel_size": 1}

        # Create results dir but no result file
        results_dir = tmp_path / "results"
        results_dir.mkdir()

        assert not sweep.is_completed(config, results_dir)

    def test_total_configs_simple(self):
        """Test total_configs calculation for simple grid."""
        param_grid = {"tensor_parallel_size": [1, 2], "max_num_seqs": [32, 64]}
        sweep = ParameterSweep(param_grid, "throughput")

        assert sweep.total_configs() == 4

    def test_total_configs_three_params(self):
        """Test total_configs calculation for three parameters."""
        param_grid = {
            "tensor_parallel_size": [1, 2, 4],
            "max_num_seqs": [32, 64, 128],
            "gpu_memory_utilization": [0.85, 0.90, 0.95],
        }
        sweep = ParameterSweep(param_grid, "throughput")

        assert sweep.total_configs() == 3 * 3 * 3

    def test_total_configs_single_value(self):
        """Test total_configs with single-valued parameter."""
        param_grid = {"tensor_parallel_size": [1]}
        sweep = ParameterSweep(param_grid, "throughput")

        assert sweep.total_configs() == 1

    def test_estimate_duration_minutes(self):
        """Test duration estimation for short sweeps."""
        param_grid = {"tensor_parallel_size": [1, 2], "max_num_seqs": [32, 64]}
        sweep = ParameterSweep(param_grid, "throughput")

        # 4 configs * 60 seconds = 240 seconds = 4 minutes
        duration = sweep.estimate_duration(60)
        assert duration == "4m"

    def test_estimate_duration_hours(self):
        """Test duration estimation for medium sweeps."""
        param_grid = {
            "tensor_parallel_size": [1, 2, 4],
            "max_num_seqs": [32, 64, 128],
        }
        sweep = ParameterSweep(param_grid, "throughput")

        # 9 configs * 400 seconds = 3600 seconds = 1 hour
        duration = sweep.estimate_duration(400)
        assert duration == "1h"

    def test_estimate_duration_days(self):
        """Test duration estimation for long sweeps."""
        param_grid = {
            "tensor_parallel_size": [1, 2, 4, 8],
            "max_num_seqs": [32, 64, 128, 256],
        }
        sweep = ParameterSweep(param_grid, "throughput")

        # 16 configs * 6000 seconds = 96000 seconds = 1 day + 2 hours + 40 minutes
        duration = sweep.estimate_duration(6000)
        assert "1d" in duration
        assert "2h" in duration

    def test_estimate_duration_zero(self):
        """Test duration estimation with zero duration."""
        param_grid = {"tensor_parallel_size": [1]}
        sweep = ParameterSweep(param_grid, "throughput")

        duration = sweep.estimate_duration(0)
        assert duration == "0m"


class TestSweepConfig:
    """Tests for SweepConfig class."""

    def test_from_yaml_valid(self, tmp_path):
        """Test loading valid YAML config."""
        yaml_path = tmp_path / "sweep.yaml"
        yaml_content = {
            "model": "Qwen/Qwen2.5-0.5B",
            "workload": "throughput",
            "duration": 300,
            "warmup_duration": 60,
            "parameters": {"tensor_parallel_size": [1, 2], "max_num_seqs": [32, 64]},
        }

        with open(yaml_path, "w") as f:
            yaml.dump(yaml_content, f)

        config = SweepConfig.from_yaml(yaml_path)

        assert config.model == "Qwen/Qwen2.5-0.5B"
        assert config.workload == "throughput"
        assert config.duration == 300
        assert config.warmup_duration == 60
        assert config.parameters == {"tensor_parallel_size": [1, 2], "max_num_seqs": [32, 64]}

    def test_from_yaml_defaults(self, tmp_path):
        """Test loading YAML with default values."""
        yaml_path = tmp_path / "sweep.yaml"
        yaml_content = {
            "model": "test-model",
            "parameters": {"tensor_parallel_size": [1]},
        }

        with open(yaml_path, "w") as f:
            yaml.dump(yaml_content, f)

        config = SweepConfig.from_yaml(yaml_path)

        assert config.model == "test-model"
        assert config.workload == "throughput"  # default
        assert config.duration == 300  # default
        assert config.warmup_duration == 60  # default

    def test_from_yaml_missing_file(self):
        """Test loading from non-existent file."""
        yaml_path = Path("/nonexistent/sweep.yaml")

        with pytest.raises(FileNotFoundError):
            SweepConfig.from_yaml(yaml_path)

    def test_from_yaml_empty_file(self, tmp_path):
        """Test loading from empty YAML file."""
        yaml_path = tmp_path / "empty.yaml"
        yaml_path.write_text("")

        with pytest.raises(ValueError, match="Empty YAML file"):
            SweepConfig.from_yaml(yaml_path)

    def test_from_yaml_missing_required_field(self, tmp_path):
        """Test loading YAML missing required field."""
        yaml_path = tmp_path / "invalid.yaml"
        yaml_content = {
            "workload": "throughput",
            "parameters": {"tensor_parallel_size": [1]},
            # Missing 'model'
        }

        with open(yaml_path, "w") as f:
            yaml.dump(yaml_content, f)

        with pytest.raises(Exception):  # Pydantic validation error
            SweepConfig.from_yaml(yaml_path)

    def test_sweep_config_model_dump(self):
        """Test that SweepConfig can be serialized."""
        config = SweepConfig(
            model="test-model",
            workload="latency",
            duration=120,
            warmup_duration=30,
            parameters={"tensor_parallel_size": [1, 2]},
        )

        data = config.model_dump()

        assert data["model"] == "test-model"
        assert data["workload"] == "latency"
        assert data["duration"] == 120
        assert data["parameters"] == {"tensor_parallel_size": [1, 2]}
