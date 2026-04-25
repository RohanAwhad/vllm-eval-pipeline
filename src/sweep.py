"""Parameter sweep engine for grid and random search."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from src.config import ServerConfig


class SweepConfig(BaseModel):
    """Configuration for a parameter sweep loaded from YAML.

    Attributes:
        model: HuggingFace model ID or path.
        workload: Workload profile name (default: throughput).
        duration: Measurement duration in seconds.
        warmup_duration: Warmup duration in seconds.
        parameters: Parameter grid as dict mapping param names to lists of values.
    """

    model: str
    workload: str = "throughput"
    duration: int = 300
    warmup_duration: int = 60
    parameters: dict[str, list]

    @classmethod
    def from_yaml(cls, path: Path) -> SweepConfig:
        """Load sweep config from YAML file.

        Args:
            path: Path to YAML configuration file.

        Returns:
            Loaded SweepConfig instance.

        Raises:
            FileNotFoundError: If YAML file doesn't exist.
            ValueError: If YAML is invalid or missing required fields.
        """
        if not path.exists():
            raise FileNotFoundError(f"Sweep config not found: {path}")

        with open(path) as f:
            data = yaml.safe_load(f)

        if data is None:
            raise ValueError(f"Empty YAML file: {path}")

        return cls(**data)


class ParameterSweep:
    """Grid/random search over vLLM configurations.

    Generates Cartesian product of all parameter values for grid search,
    or samples randomly from the parameter space.
    """

    def __init__(self, param_grid: dict[str, list], workload: str):
        """Initialize parameter sweep.

        Args:
            param_grid: Dict mapping parameter names to lists of values.
            workload: Workload profile name.
        """
        self.param_grid = param_grid
        self.workload = workload

    def generate_configs(self) -> Iterator[dict[str, Any]]:
        """Yield Cartesian product of all parameters (grid search).

        Uses itertools.product to generate all possible combinations.

        Yields:
            Config dict with parameter values.
        """
        import itertools

        # Extract parameter names and value lists
        param_names = list(self.param_grid.keys())
        param_values = [self.param_grid[name] for name in param_names]

        # Generate Cartesian product
        for values in itertools.product(*param_values):
            yield dict(zip(param_names, values))

    def random_sample(self, n: int) -> list[dict[str, Any]]:
        """Sample n random configurations from the grid.

        Args:
            n: Number of random samples to generate.

        Returns:
            List of random config dicts (may be fewer than n if grid is smaller).
        """
        import random

        # Generate all configs first
        all_configs = list(self.generate_configs())

        # Sample min(n, total_configs) without replacement
        sample_size = min(n, len(all_configs))
        return random.sample(all_configs, sample_size)

    def config_hash(self, config: dict[str, Any]) -> str:
        """Deterministic hash for a config (for resume/dedup).

        Args:
            config: Configuration dict.

        Returns:
            First 8 characters of SHA256 hash of sorted JSON.
        """
        # Sort keys for deterministic JSON
        config_json = json.dumps(config, sort_keys=True)
        hash_obj = hashlib.sha256(config_json.encode())
        return hash_obj.hexdigest()[:8]

    def is_completed(self, config: dict[str, Any], results_dir: Path) -> bool:
        """Check if a result file already exists for this config.

        Args:
            config: Configuration dict.
            results_dir: Base results directory to search.

        Returns:
            True if result file exists for this config hash.
        """
        config_hash = self.config_hash(config)
        results_path = Path(results_dir)

        if not results_path.exists():
            return False

        # Search for JSON files with matching hash in filename
        # Results are stored as: results/{date}/{workload}/{hash}.json
        for json_file in results_path.rglob(f"{config_hash}.json"):
            return True

        return False

    def total_configs(self) -> int:
        """Total number of configurations in the grid.

        Returns:
            Total number of unique parameter combinations.
        """
        total = 1
        for values in self.param_grid.values():
            total *= len(values)
        return total

    def estimate_duration(self, duration_per_config: int) -> str:
        """Estimate total sweep time as human-readable string.

        Args:
            duration_per_config: Estimated duration for one config in seconds.

        Returns:
            Human-readable duration string (e.g., "2h 30m", "45m", "1d 3h").
        """
        total_seconds = self.total_configs() * duration_per_config

        days = total_seconds // 86400
        hours = (total_seconds % 86400) // 3600
        minutes = (total_seconds % 3600) // 60

        parts = []
        if days > 0:
            parts.append(f"{days}d")
        if hours > 0:
            parts.append(f"{hours}h")
        if minutes > 0 or not parts:
            parts.append(f"{minutes}m")

        return " ".join(parts)

    def validate_config(self, config: dict[str, Any]) -> None:
        """Validate that a config can be converted to ServerConfig.

        Args:
            config: Configuration dict to validate.

        Raises:
            ValueError: If config is invalid.
        """
        try:
            ServerConfig(**config)
        except Exception as e:
            raise ValueError(f"Invalid config {config}: {e}")
