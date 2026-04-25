# vLLM Benchmark Pipeline — Project Specification

## What We're Building

An automated evaluation pipeline that:

1. **Benchmarks vLLM configurations** across multiple workload profiles
2. **Collects Prometheus metrics** from vLLM's built-in metrics endpoint
3. **Generates dashboards** (Grafana-compatible JSON) for visualization
4. **Identifies optimal parameters** via systematic parameter sweeps

## Architecture

```
CLI entrypoint (src/cli.py)
  ├── BenchmarkRunner (src/benchmark.py)
  │   ├── WorkloadProfile (src/workloads.py) — defines request patterns
  │   ├── VLLMServer (src/server.py) — manages vLLM process lifecycle
  │   ├── MetricsCollector (src/metrics.py) — scrapes Prometheus /metrics
  │   └── ResultStore (src/results.py) — persists structured JSON results
  ├── ParameterSweep (src/sweep.py) — grid/random search over configs
  ├── Analyzer (src/analyzer.py) — identifies optimal configs
  └── DashboardGenerator (dashboards/generator.py) — Grafana JSON
```

## Workload Profiles

1. **Throughput**: High batch size, many concurrent requests, measure tokens/sec
2. **Latency**: Single requests, measure P50/P95/P99 TTFT and TPS
3. **Mixed**: Realistic traffic pattern with varying concurrency and prompt lengths
4. **Long-context**: 8K-32K token prompts, measure quality of KV cache management

## vLLM Parameters to Sweep

- `tensor-parallel-size`: 1, 2, 4
- `max-num-seqs`: 32, 64, 128, 256
- `gpu-memory-utilization`: 0.85, 0.90, 0.95
- `enforce-eager` vs default (CUDA graphs)
- `enable-chunked-prefill`: true/false
- `max-model-len`: 4096, 8192, 16384
- Quantization: none, fp8, awq

## Prometheus Metrics to Collect

From vLLM's built-in `/metrics` endpoint:
- `vllm:num_requests_running` — concurrent requests
- `vllm:num_requests_waiting` — queue depth
- `vllm:num_requests_swapped` — swapped requests
- `vllm:avg_prompt_throughput_toks_per_s` — input throughput
- `vllm:avg_generation_throughput_toks_per_s` — output throughput
- `vllm:gpu_cache_usage_perc` — KV cache utilization
- `vllm:cpu_cache_usage_perc` — CPU cache utilization
- Request latency histograms (e2e, TTFT, TPS)

## Output Format

### Benchmark Results (JSON)
```json
{
  "run_id": "uuid",
  "timestamp": "ISO8601",
  "model": "model-name",
  "config": { "tp": 4, "max_num_seqs": 128, ... },
  "workload": "throughput",
  "metrics": {
    "throughput_tps": 1234.5,
    "latency_p50_ms": 45.2,
    "latency_p95_ms": 89.1,
    "latency_p99_ms": 120.3,
    "ttft_p50_ms": 12.1,
    "gpu_cache_usage_avg": 0.78,
    "gpu_memory_peak_gb": 72.1
  },
  "duration_seconds": 300
}
```

### Dashboard (Grafana JSON)
- Throughput over time panel
- Latency distribution panel  
- GPU cache utilization panel
- Parameter comparison table

## Hardware

- 4x NVIDIA H100 80GB (CUDA_VISIBLE_DEVICES=4,5,6,7)
- Use a small model for initial dev/testing (e.g., Qwen/Qwen2.5-0.5B or similar)
- Scale to larger models (7B, 14B) once pipeline is stable

## Tech Stack

- Python 3.11+
- vLLM (latest)
- prometheus_client for custom metrics
- httpx/aiohttp for async HTTP
- Click or Typer for CLI
- pydantic for config/result models
- pytest for testing
