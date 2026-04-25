# vLLM Benchmark Pipeline

Automated evaluation pipeline that benchmarks vLLM serving configurations across multiple workload profiles. Hosts vLLM servers, runs workloads, collects Prometheus metrics, and identifies optimal serving parameters.

## Quick Start

```bash
uv sync

# Single benchmark
CUDA_VISIBLE_DEVICES=4,5,6,7 uv run python -m src.cli run \
  --model Qwen/Qwen2.5-0.5B \
  --workload throughput \
  --duration 60 \
  --warmup-duration 15 \
  --output-dir results

# Parameter sweep
CUDA_VISIBLE_DEVICES=4,5,6,7 uv run python -m src.cli sweep \
  --config configs/throughput_sweep.yaml \
  --output-dir results

# Analyze results
uv run python -m src.cli analyze \
  --results-dir results \
  --objective max_throughput \
  --show-pareto

# Generate Grafana dashboard
uv run python -m src.cli dashboard --output dashboards/vllm_benchmark.json
```

## How It Works

Each benchmark run:

1. **Starts a fresh vLLM server** with the specified config (`src/server.py`)
2. **Waits for health check** (polls `/health` for up to 120s)
3. **Runs warmup** phase (synthetic requests to fill caches)
4. **Executes workload** for the measurement duration
5. **Scrapes Prometheus metrics** from vLLM's `/metrics` endpoint
6. **Kills the server** and saves results as structured JSON

For sweeps, this cycle repeats for every parameter combination in the grid.

## Workload Profiles

| Profile | Concurrency | What It Measures |
|---------|-------------|-----------------|
| `throughput` | 64 | Max tokens/sec under sustained load |
| `latency` | 1 | P50/P95/P99 TTFT and end-to-end latency |
| `mixed` | 10 req/s | Realistic traffic with varying prompt lengths |
| `long-context` | 2 | 8K-32K token prompts, KV cache behavior |

```bash
# Override default concurrency
uv run python -m src.cli run --model ... --workload throughput --concurrency 128
uv run python -m src.cli run --model ... --workload mixed --request-rate 20
```

## Sweep Configuration

Sweep configs are YAML files defining a parameter grid:

```yaml
# configs/throughput_sweep.yaml
model: "Qwen/Qwen2.5-0.5B"
workload: "throughput"
duration: 300
warmup_duration: 60
parameters:
  tensor_parallel_size: [1, 2, 4]
  max_num_seqs: [32, 64, 128]
  gpu_memory_utilization: [0.85, 0.90, 0.95]
```

This produces 27 configs (3x3x3 grid). Estimated time: ~3 hours.

```bash
# Preview without running
uv run python -m src.cli sweep --config configs/throughput_sweep.yaml --dry-run

# Random sample 5 configs from the grid
uv run python -m src.cli sweep --config configs/throughput_sweep.yaml --random-samples 5

# Resume interrupted sweep (skips completed configs)
uv run python -m src.cli sweep --config configs/throughput_sweep.yaml --resume
```

## Server Parameters

| Parameter | CLI Flag | Values | Default |
|-----------|----------|--------|---------|
| Tensor parallelism | `--tensor-parallel-size` | 1, 2, 4, 8 | 1 |
| Max sequences | `--max-num-seqs` | any int | 128 |
| GPU memory | `--gpu-memory-utilization` | 0.1-0.99 | 0.90 |
| CUDA graphs | `--enforce-eager` | flag | false |
| Chunked prefill | `--enable-chunked-prefill` | flag | false |
| Server port | `--port` | any int | 8000 |

## Analyzing Results

```bash
# Top 10 configs by throughput
uv run python -m src.cli analyze --results-dir results --objective max_throughput

# Top configs by latency
uv run python -m src.cli analyze --results-dir results --objective min_latency

# Balanced (throughput/latency tradeoff)
uv run python -m src.cli analyze --results-dir results --objective balanced

# Pareto frontier
uv run python -m src.cli analyze --results-dir results --show-pareto

# Group by parameter
uv run python -m src.cli analyze --results-dir results --group-by tensor_parallel_size
```

## Result Format

Results are saved as JSON under `results/<date>/<workload>/<run_id>.json`:

```json
{
  "run_id": "bdb1cd79-f4f7-4225-ab2e-d366a5d1b3fc",
  "timestamp": "2026-04-25T18:28:42",
  "model": "Qwen/Qwen2.5-0.5B",
  "config": {
    "tensor_parallel_size": 1,
    "max_num_seqs": 64,
    "gpu_memory_utilization": 0.9,
    "enforce_eager": false,
    "enable_chunked_prefill": false
  },
  "workload": "throughput",
  "metrics": {
    "throughput_tps": 85657.52,
    "latency_p50_ms": 411.97,
    "latency_p95_ms": 580.22,
    "latency_p99_ms": 589.42,
    "ttft_p50_ms": 4.18,
    "ttft_p95_ms": 5.87,
    "gpu_cache_usage_avg": null,
    "gpu_memory_peak_gb": null
  },
  "duration_seconds": 65.24
}
```

## Grafana Dashboard

Generate a Grafana-compatible dashboard JSON with pre-configured vLLM panels:

```bash
uv run python -m src.cli dashboard \
  --output dashboards/vllm_benchmark.json \
  --model-name "vLLM H100" \
  --datasource Prometheus
```

Panels included: generation throughput, prompt throughput, request latency histogram, TTFT, GPU cache usage, running/waiting/swapped requests, batch size, queue depth.

Import into Grafana: Dashboards > Import > Upload JSON.

## Project Structure

```
src/
  cli.py          -- Typer CLI (run, sweep, analyze, dashboard)
  benchmark.py    -- BenchmarkRunner orchestrator
  server.py       -- vLLM server lifecycle (async context manager)
  workloads.py    -- 4 workload profiles (Protocol-based)
  metrics.py      -- Prometheus /metrics scraper
  results.py      -- Pydantic result models + ResultStore
  config.py       -- ServerConfig + BenchmarkConfig models
  sweep.py        -- Parameter sweep engine (grid search, resume)
  analyzer.py     -- Result analysis, Pareto frontier
  logging.py      -- structlog configuration
configs/          -- YAML sweep configurations
dashboards/       -- Grafana dashboard generator
tests/            -- 119 tests (pytest)
results/          -- Benchmark output (gitignored)
```

## Development

```bash
uv run pytest -v                # Run tests
uv run ruff check .             # Lint
uv run mypy src/                # Type check
uv run pytest --cov=src -v      # Coverage
```
