# vLLM Benchmark Pipeline

## Build & Run
```bash
# Install deps (use uv from the project root)
uv sync

# Run CLI
uv run python -m src.cli --help

# Run benchmarks
CUDA_VISIBLE_DEVICES=4,5,6,7 uv run python -m src.cli run --workload throughput
```

## Test
```bash
uv run pytest -v
uv run pytest tests/test_benchmark.py -v
```

## Lint & Type Check
```bash
uv run ruff check .
uv run mypy src/
```

## Architecture
- `src/` — main source code
  - `cli.py` — CLI entrypoint (Typer)
  - `benchmark.py` — BenchmarkRunner orchestrator
  - `server.py` — vLLM server lifecycle management
  - `workloads.py` — workload profile definitions
  - `metrics.py` — Prometheus metrics collector
  - `results.py` — structured JSON result storage
  - `sweep.py` — parameter sweep logic
  - `analyzer.py` — identifies optimal configurations
- `configs/` — YAML benchmark configurations
- `dashboards/` — Grafana dashboard JSON generator
- `eval/` — factory eval scripts
- `tests/` — pytest test suite

## Environment
- GPUs: CUDA_VISIBLE_DEVICES=4,5,6,7 (4x H100 80GB)
- Always set CUDA_VISIBLE_DEVICES before any GPU operation
- Use small models (Qwen/Qwen2.5-0.5B) for dev/testing
- Target vLLM as serving backend

## Style
- Python 3.11+ (use X | Y unions)
- Pydantic v2 for config/result models
- Type hints everywhere
- structlog for logging
- 100 char line length
