# vLLM Benchmark Pipeline - Research Report

**Date:** 2026-04-25  
**Project:** vLLM Benchmark Factory  
**Researcher:** Claude (Research Agent)

## Executive Summary

This report provides comprehensive research for building an automated vLLM benchmark pipeline that orchestrates parameter sweeps, collects Prometheus metrics, generates Grafana dashboards, and identifies optimal serving configurations. The research covers existing tools, architecture patterns, technical decisions, and potential pitfalls based on current vLLM best practices and the broader ML serving ecosystem.

---

## 1. Similar Projects and Tools

### 1.1 vLLM Built-in Benchmarking Tools

**vLLM Official Benchmark Suite:**
- `vllm bench serve` - Official CLI for benchmarking vLLM serving endpoints
- `benchmark_serving.py` - Legacy script for comprehensive serving benchmarks
- `vllm bench sweep serve_workload` - Built-in parameter sweep for latency/throughput tradeoffs

**Key Features:**
- Supports multiple backends (vLLM, OpenAI, TGI, LMDeploy, SgLang)
- Dataset support: ShareGPT, BurstGPT, Sonnet, HuggingFace, Random
- Metrics: TTFT (Time to First Token), TPOT (Time Per Output Token), ITL (Inter-Token Latency), E2E latency
- Concurrency and request rate control
- Result saving to JSON/JSONL files

**Reference:** [vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/), [benchmark_serving.py](https://github.com/vllm-project/vllm/blob/main/benchmarks/benchmark_serving.py)

### 1.2 Third-Party Benchmark Tools

**gjgjos/vllm_benchmark_serving:**
- Benchmarking framework for evaluating vLLM across different configurations
- Includes tools for automated testing and latency/throughput analysis
- Focuses on reproducibility

**GuideLLM:**
- Comprehensive LLM serving evaluation framework
- Supports direct collection from Prometheus `/metrics` endpoint
- More feature-rich but heavier dependency

**Reference:** [vllm_benchmark_serving](https://github.com/gjgjos/vllm_benchmark_serving), [GuideLLM Issue #457](https://github.com/vllm-project/guidellm/issues/457)

### 1.3 Grafana Dashboard Generation Tools

**grafanalib (Recommended):**
- Official Python library for generating Grafana dashboards programmatically
- Dashboards-as-code approach with version control
- Simple API: `Dashboard()` → `generate-dashboard` → JSON
- Installation: `pip install grafanalib`

**grafana_dashboard_python:**
- Bidirectional conversion: JSON ↔ Python
- Good for migrating existing dashboards to code

**Grafonnet:**
- Uses Jsonnet instead of Python
- More functional programming style

**Reference:** [grafanalib](https://github.com/weaveworks/grafanalib), [Grafana Dashboard JSON Model Guide](https://oneuptime.com/blog/post/2026-01-30-grafana-dashboard-json-model/view)

---

## 2. Architecture Patterns

### 2.1 Recommended Overall Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ CLI Layer (Typer)                                           │
│  - Command routing                                          │
│  - Argument parsing and validation                          │
│  - Rich output formatting                                   │
└──────────────────┬──────────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────────┐
│ BenchmarkRunner (Orchestrator)                              │
│  - Coordinate benchmark lifecycle                           │
│  - Manage result collection                                 │
│  - Handle errors and cleanup                                │
└──┬────────┬────────┬────────┬────────┬───────────────────┬──┘
   │        │        │        │        │                   │
   │        │        │        │        │                   │
   ▼        ▼        ▼        ▼        ▼                   ▼
┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐         ┌──────┐
│Server│ │Workld│ │Metric│ │Result│ │ Sweep│         │Analyz│
│Mgr   │ │Prof  │ │Collec│ │Store │ │ Engne│         │er    │
└──────┘ └──────┘ └──────┘ └──────┘ └──────┘         └──────┘
                                                           │
                                                           ▼
                                                    ┌──────────┐
                                                    │Dashboard │
                                                    │Generator │
                                                    └──────────┘
```

### 2.2 Component Architecture Patterns

#### Server Lifecycle Management Pattern
```python
# Context manager pattern for vLLM server lifecycle
class VLLMServer:
    async def __aenter__(self):
        # 1. Launch subprocess with subprocess.Popen()
        # 2. Wait for /health endpoint (16+ seconds typical)
        # 3. Verify readiness with test request
        # 4. Return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        # 1. Send SIGTERM to process
        # 2. Wait with timeout
        # 3. Force SIGKILL if needed
        # 4. Clear GPU memory: torch.cuda.empty_cache()
        # 5. Optional: ray.shutdown() if using Ray
```

**Key Pattern:** Use async context manager to guarantee cleanup even on errors.

#### Metrics Collection Pattern
```python
# Pull-based metrics scraping
class MetricsCollector:
    def __init__(self, base_url: str):
        self.client = httpx.AsyncClient()
        self.metrics_url = f"{base_url}/metrics"
    
    async def scrape(self) -> dict[str, float]:
        # 1. GET /metrics endpoint
        # 2. Parse Prometheus text format
        # 3. Extract vllm: prefixed metrics
        # 4. Return structured dict
```

**Alternative Pattern:** Use prometheus_api_client for parsing if needed, but httpx + simple regex is lightweight.

#### Workload Profile Pattern
```python
# Strategy pattern for different workload types
class WorkloadProfile(Protocol):
    async def generate_requests(self) -> AsyncIterator[Request]:
        ...
    
    def get_metrics_of_interest(self) -> list[str]:
        ...

class ThroughputWorkload(WorkloadProfile):
    # High concurrency, measure tokens/sec
    
class LatencyWorkload(WorkloadProfile):
    # Single requests, measure P50/P95/P99
```

**Key Pattern:** Use Protocol (structural typing) for extensibility without inheritance complexity.

#### Parameter Sweep Pattern
```python
# Generator pattern for parameter combinations
class ParameterSweep:
    def __init__(self, param_grid: dict[str, list]):
        self.param_grid = param_grid
    
    def __iter__(self) -> Iterator[dict]:
        # Yield Cartesian product of all parameters
        # Use itertools.product() for grid search
```

**Alternative:** Support random sampling for large parameter spaces.

---

## 3. Key Technical Decisions

### 3.1 vLLM Server Lifecycle Management

**Decision: Use subprocess.Popen() + async health checks**

**Rationale:**
- vLLM doesn't provide stable Python API for server lifecycle
- subprocess gives full control over process lifecycle
- Can capture stdout/stderr for debugging
- Easy to set CUDA_VISIBLE_DEVICES per run

**Implementation Details:**
```python
import subprocess
import asyncio
import httpx

async def start_vllm_server(
    model: str,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.90,
    port: int = 8000,
    **kwargs
) -> subprocess.Popen:
    # Build command
    cmd = [
        "vllm", "serve", model,
        f"--tensor-parallel-size={tensor_parallel_size}",
        f"--gpu-memory-utilization={gpu_memory_utilization}",
        f"--port={port}",
    ]
    
    # Set environment
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"  # From project spec
    
    # Launch process
    process = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    
    # Wait for health endpoint with timeout
    await wait_for_health(f"http://localhost:{port}", timeout=120)
    
    return process
```

**Health Check Strategy:**
- Poll `/health` endpoint every 2 seconds
- 120-second timeout (vLLM can take 16+ seconds to start)
- Consider `/ready` endpoint if available (newer vLLM versions)
- Perform test inference request to verify GPU readiness

**References:** [vLLM Health Check Issue #6073](https://github.com/vllm-project/vllm/issues/6073), [vLLM API Server Source](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/api_server.py)

### 3.2 Prometheus Metrics Collection

**Decision: Direct HTTP scraping of /metrics endpoint**

**Rationale:**
- vLLM exposes Prometheus metrics by default on `/metrics`
- No need for prometheus_client server (vLLM handles it)
- Simple HTTP GET with httpx
- Parse text format or use prometheus_client parser

**Metrics to Collect:**

| Metric Name | Type | Purpose |
|-------------|------|---------|
| `vllm:num_requests_running` | Gauge | Active request count |
| `vllm:num_requests_waiting` | Gauge | Queue depth |
| `vllm:num_requests_swapped` | Gauge | Memory pressure indicator |
| `vllm:avg_prompt_throughput_toks_per_s` | Gauge | Input throughput |
| `vllm:avg_generation_throughput_toks_per_s` | Gauge | Output throughput |
| `vllm:gpu_cache_usage_perc` | Gauge | KV cache utilization |
| `vllm:e2e_request_latency_seconds_bucket` | Histogram | E2E latency distribution |
| `vllm:request_prompt_tokens` | Histogram | Prompt length distribution |
| `vllm:request_generation_tokens` | Histogram | Generation length distribution |

**Implementation Pattern:**
```python
async def scrape_metrics(url: str) -> dict[str, float]:
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{url}/metrics")
        resp.raise_for_status()
        
        # Parse Prometheus text format
        metrics = {}
        for line in resp.text.splitlines():
            if line.startswith("vllm:"):
                # Simple parsing for gauges
                match = re.match(r'vllm:(\w+)\s+([\d.]+)', line)
                if match:
                    metrics[match.group(1)] = float(match.group(2))
        
        return metrics
```

**Collection Timing:**
- Warm-up period: 30 seconds (discard initial metrics)
- Steady-state: 60-300 seconds depending on workload
- Scrape interval: 5 seconds
- Aggregate to P50/P95/P99 for histograms

**References:** [vLLM Metrics Documentation](https://docs.vllm.ai/en/stable/design/metrics/), [vLLM Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/)

### 3.3 Workload Profile Design

**Decision: Separate classes per workload type with common interface**

**Workload Types:**

1. **Throughput Workload**
   - Goal: Maximize tokens/second
   - Pattern: High concurrency (64-128), sustained load
   - Metrics: `avg_generation_throughput_toks_per_s`, `num_requests_running`
   
2. **Latency Workload**
   - Goal: Minimize P95/P99 latency
   - Pattern: Low concurrency (1-8), sequential requests
   - Metrics: `e2e_request_latency_seconds` (P50/P95/P99), TTFT
   
3. **Mixed Workload**
   - Goal: Realistic traffic simulation
   - Pattern: Poisson arrival process, varying prompt lengths
   - Metrics: All of the above
   
4. **Long-Context Workload**
   - Goal: Test KV cache management
   - Pattern: 8K-32K token prompts
   - Metrics: `gpu_cache_usage_perc`, latency at various context lengths

**Request Generation Pattern:**
```python
class WorkloadProfile(Protocol):
    async def generate_requests(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        duration: int
    ) -> list[RequestResult]:
        ...

class ThroughputWorkload:
    def __init__(self, concurrency: int = 64, target_qps: float = None):
        self.concurrency = concurrency
        self.target_qps = target_qps
    
    async def generate_requests(self, client, endpoint, duration):
        # Use asyncio.Semaphore for concurrency control
        # Use asyncio.sleep() for rate limiting if target_qps set
        # Return list of (latency, tokens_generated) tuples
```

**Request Dataset:**
- Use ShareGPT dataset for realistic prompts
- Fall back to random generation for quick tests
- Support custom JSONL format for reproducibility

**References:** [vLLM Benchmark Best Practices](https://docs.vllm.ai/en/latest/benchmarking/sweeps/), [Red Hat vLLM Tuning Guide](https://developers.redhat.com/articles/2026/03/03/practical-strategies-vllm-performance-tuning)

### 3.4 Parameter Sweep Implementation

**Decision: Grid search with Cartesian product, support for resume**

**Parameter Grid Example:**
```yaml
# configs/sweep_config.yaml
parameters:
  tensor_parallel_size: [1, 2, 4]
  max_num_seqs: [32, 64, 128]
  gpu_memory_utilization: [0.85, 0.90, 0.95]
  enforce_eager: [true, false]
  enable_chunked_prefill: [true, false]
```

**Implementation Pattern:**
```python
from itertools import product
from pathlib import Path
import hashlib

class ParameterSweep:
    def __init__(self, param_grid: dict[str, list], workload: str):
        self.param_grid = param_grid
        self.workload = workload
        self.results_dir = Path("results")
    
    def generate_configs(self) -> Iterator[dict]:
        keys = self.param_grid.keys()
        for values in product(*self.param_grid.values()):
            yield dict(zip(keys, values))
    
    def config_hash(self, config: dict) -> str:
        # Deterministic hash for resume capability
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:8]
    
    def is_completed(self, config: dict) -> bool:
        # Check if result file exists
        result_file = self.results_dir / f"{self.config_hash(config)}.json"
        return result_file.exists()
```

**Resume Support:**
- Save results immediately after each config completes
- Use config hash as filename for idempotency
- Skip configs with existing results on resume

**Dry Run:**
- Implement `--dry-run` flag to show all configs without running
- Estimate total runtime based on duration per config

**References:** [vLLM Parameter Sweeps](https://docs.vllm.ai/en/latest/benchmarking/sweeps/), [Grid Search Best Practices](https://www.grid.ai/hyperparameter-sweeps-important-to-production-ml/)

### 3.5 Grafana Dashboard Generation

**Decision: Use grafanalib for programmatic dashboard generation**

**Rationale:**
- Official Python library for Grafana dashboards
- Type-safe API (good for mypy)
- Version control dashboards alongside code
- Easy to template for different models/configs

**Implementation Pattern:**
```python
from grafanalib.core import (
    Dashboard, TimeSeries, Target, GridPos,
)

def generate_benchmark_dashboard(
    model_name: str,
    datasource: str = "Prometheus"
) -> Dashboard:
    return Dashboard(
        title=f"vLLM Benchmark - {model_name}",
        panels=[
            TimeSeries(
                title="Throughput (tokens/sec)",
                gridPos=GridPos(h=8, w=12, x=0, y=0),
                targets=[
                    Target(
                        expr='vllm:avg_generation_throughput_toks_per_s',
                        legendFormat='Output Throughput',
                        datasource=datasource,
                    ),
                ],
            ),
            # More panels...
        ],
    ).auto_panel_ids()

# Generate JSON
dashboard = generate_benchmark_dashboard("Qwen2.5-0.5B")
json_str = _generate_dashboard_json(dashboard)
```

**Panel Types:**
- TimeSeries: Throughput, latency over time
- Gauge: Current GPU cache usage
- Table: Parameter comparison matrix
- Heatmap: Latency distribution

**References:** [grafanalib Getting Started](https://grafanalib.readthedocs.io/en/stable/getting-started.html), [Grafana as Code Blog](https://grafana.com/blog/2020/02/26/how-to-configure-grafana-as-code/)

### 3.6 Result Storage Format

**Decision: Structured JSON with Pydantic models**

**Schema:**
```python
from pydantic import BaseModel, Field
from datetime import datetime
from uuid import UUID, uuid4

class BenchmarkConfig(BaseModel):
    tensor_parallel_size: int
    max_num_seqs: int
    gpu_memory_utilization: float
    enforce_eager: bool
    enable_chunked_prefill: bool
    max_model_len: int | None = None

class BenchmarkMetrics(BaseModel):
    throughput_tps: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    gpu_cache_usage_avg: float
    gpu_memory_peak_gb: float | None = None

class BenchmarkResult(BaseModel):
    run_id: UUID = Field(default_factory=uuid4)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    model: str
    config: BenchmarkConfig
    workload: str
    metrics: BenchmarkMetrics
    duration_seconds: float
    
    def save(self, path: Path):
        path.write_text(self.model_dump_json(indent=2))
```

**Storage Structure:**
```
results/
├── 2026-04-25/
│   ├── throughput/
│   │   ├── abc123de.json  # config hash
│   │   ├── def456gh.json
│   │   └── ...
│   └── latency/
│       └── ...
└── summary.jsonl  # One line per result for easy analysis
```

---

## 4. Potential Pitfalls and Mitigations

### 4.1 GPU Memory Management Between Runs

**Pitfall:** GPU memory not fully released between benchmark runs, causing OOM errors.

**Root Cause:**
- CUDA graphs allocate persistent memory when `enforce_eager=False`
- Only ~300MB released in eager mode vs ~1.2GB lingering with CUDA graphs
- Ray worker processes may hold onto GPU memory

**Mitigation Strategy:**

1. **Aggressive cleanup between runs:**
```python
async def cleanup_gpu():
    # Terminate vLLM process
    process.terminate()
    await asyncio.sleep(2)
    process.kill()
    
    # Python-side cleanup
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    
    # Ray cleanup if used
    import ray
    if ray.is_initialized():
        ray.shutdown()
    
    # Wait for GPU to settle
    await asyncio.sleep(5)
```

2. **Use enforce_eager=True for parameter sweeps:**
   - More reliable memory cleanup
   - Slight performance hit acceptable for benchmarking
   - Switch to CUDA graphs only for final production config

3. **Monitor GPU memory before each run:**
```python
import subprocess
def get_gpu_memory_used() -> float:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    return float(result.stdout.strip().split()[0])

# Before starting new run
mem_used = get_gpu_memory_used()
if mem_used > 1000:  # >1GB baseline usage
    logger.warning("High GPU memory baseline: {mem_used}MB")
    # Wait or fail
```

**References:** [vLLM Memory Cleanup Issue #3874](https://github.com/vllm-project/vllm/issues/3874), [vLLM Conserving Memory](https://docs.vllm.ai/en/latest/configuration/conserving_memory/)

### 4.2 vLLM Server Startup Time and Readiness

**Pitfall:** Server health check passes but server isn't truly ready for load.

**Root Cause:**
- `/health` endpoint returns 200 when API server starts (~16s)
- Model weights may still be loading
- GPU initialization may not be complete
- First request can take significantly longer

**Mitigation Strategy:**

1. **Multi-stage health check:**
```python
async def wait_for_server_ready(base_url: str, timeout: int = 120):
    # Stage 1: Wait for /health endpoint
    await poll_endpoint(f"{base_url}/health", timeout=timeout)
    
    # Stage 2: Wait for /v1/models endpoint
    await poll_endpoint(f"{base_url}/v1/models", timeout=30)
    
    # Stage 3: Send warmup request
    await send_warmup_request(base_url, timeout=60)
    
    # Stage 4: Verify metrics endpoint
    metrics = await scrape_metrics(base_url)
    assert len(metrics) > 0, "No metrics available"
```

2. **Warmup requests:**
```python
async def send_warmup_request(base_url: str, timeout: int = 60):
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_name,
                "prompt": "Hello",
                "max_tokens": 10,
            }
        )
        resp.raise_for_status()
        # Discard result, just ensure it works
```

3. **Generous timeouts:**
- Initial startup: 120 seconds
- Warmup request: 60 seconds
- Use exponential backoff for polling

**References:** [vLLM Readiness Endpoint Issue #6073](https://github.com/vllm-project/vllm/issues/6073), [vLLM Health Check Documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/vllm_backend/docs/health_check.html)

### 4.3 Metric Collection Timing

**Pitfall:** Collecting metrics too early or too late, missing steady-state behavior.

**Root Cause:**
- Cold start effects in first 30-60 seconds
- GPU frequency scaling and thermal throttling
- KV cache warmup period

**Mitigation Strategy:**

1. **Three-phase benchmark:**
```python
class BenchmarkPhase(Enum):
    WARMUP = "warmup"
    MEASUREMENT = "measurement"
    COOLDOWN = "cooldown"

async def run_benchmark(duration: int = 300):
    # Phase 1: Warmup (discard metrics)
    await run_workload(duration=60, phase=BenchmarkPhase.WARMUP)
    
    # Phase 2: Measurement (collect metrics)
    results = await run_workload(duration=duration, phase=BenchmarkPhase.MEASUREMENT)
    
    # Phase 3: Cooldown (optional, check for leaks)
    await run_workload(duration=30, phase=BenchmarkPhase.COOLDOWN)
    
    return results
```

2. **Metric scraping strategy:**
```python
# Scrape at regular intervals
scrape_interval = 5  # seconds
measurements = []

async def metric_collector(duration: int):
    start = time.time()
    while time.time() - start < duration:
        metrics = await scrape_metrics(base_url)
        metrics["timestamp"] = time.time()
        measurements.append(metrics)
        await asyncio.sleep(scrape_interval)
    
    # Aggregate to final metrics
    return aggregate_measurements(measurements)
```

3. **Detect steady-state:**
```python
def is_steady_state(metrics: list[dict], window: int = 10) -> bool:
    # Check if throughput variance is low in recent window
    recent_throughput = [m["avg_generation_throughput_toks_per_s"] 
                         for m in metrics[-window:]]
    variance = np.var(recent_throughput)
    return variance < threshold
```

**References:** [Red Hat vLLM Performance Tuning](https://developers.redhat.com/articles/2026/03/03/practical-strategies-vllm-performance-tuning), [vLLM Benchmarking Guide](https://medium.com/@kimdoil1211/benchmarking-vllm-inference-performance-measuring-latency-throughput-and-more-1dba830c5444)

### 4.4 Large Parameter Sweep Time Management

**Pitfall:** Full grid search takes too long (days/weeks for large grids).

**Example:** 
- 3 TP sizes × 4 max_num_seqs × 3 GPU util × 2 eager × 2 chunked_prefill = 144 configs
- 5 minutes per config × 144 = 12 hours (manageable)
- But 8 parameters × 4 values each = 65,536 configs → 228 days!

**Mitigation Strategy:**

1. **Hierarchical search:**
```python
# Phase 1: Coarse grid (few samples per dimension)
coarse_grid = {
    "tensor_parallel_size": [1, 4],
    "max_num_seqs": [32, 128],
    "gpu_memory_utilization": [0.85, 0.95],
}

# Phase 2: Refine around best configs
best_config = analyze_results(coarse_results)
fine_grid = {
    "max_num_seqs": [best_config["max_num_seqs"] - 16, 
                     best_config["max_num_seqs"],
                     best_config["max_num_seqs"] + 16],
}
```

2. **Random search for large spaces:**
```python
def random_sample(param_grid: dict, n_samples: int) -> list[dict]:
    # Sample n_samples random combinations instead of full grid
    configs = []
    for _ in range(n_samples):
        config = {k: random.choice(v) for k, v in param_grid.items()}
        configs.append(config)
    return configs
```

3. **Early stopping:**
```python
def should_continue_sweep(results: list[BenchmarkResult]) -> bool:
    # Stop if no improvement in last N configs
    recent = results[-10:]
    best_overall = max(results, key=lambda r: r.metrics.throughput_tps)
    best_recent = max(recent, key=lambda r: r.metrics.throughput_tps)
    
    return best_recent.metrics.throughput_tps >= best_overall.metrics.throughput_tps * 0.95
```

4. **Distributed sweep:**
```python
# Run multiple configs in parallel on different GPU sets
# E.g., 4 H100s can run 4 independent TP=1 benchmarks simultaneously
# Or 2 independent TP=2 benchmarks
```

**References:** [Parameter Sweep Best Practices](https://www.grid.ai/hyperparameter-sweeps-important-to-production-ml/), [Smarter Parameter Sweeps](https://medium.com/rants-on-machine-learning/smarter-parameter-sweeps-or-why-grid-search-is-plain-stupid-c17d97a0e881)

### 4.5 Prometheus Metrics Parsing

**Pitfall:** Prometheus text format is complex, especially for histograms.

**Challenges:**
- Histogram buckets spread across multiple lines
- Labels need careful parsing
- Summaries vs histograms vs gauges

**Mitigation Strategy:**

1. **Use prometheus_client parser:**
```python
from prometheus_client.parser import text_string_to_metric_families

async def parse_metrics(text: str) -> dict[str, Any]:
    metrics = {}
    for family in text_string_to_metric_families(text):
        if family.name.startswith("vllm:"):
            if family.type == "gauge":
                metrics[family.name] = family.samples[0].value
            elif family.type == "histogram":
                # Extract percentiles from buckets
                metrics[family.name] = parse_histogram(family)
    return metrics
```

2. **Focus on gauges for simplicity:**
   - Most important vLLM metrics are gauges
   - Histograms need complex percentile calculation
   - Can derive latency percentiles from request-level timing

3. **Request-level timing:**
```python
# Instead of parsing histogram, time each request directly
async def timed_request(client, prompt):
    start = time.time()
    response = await client.post(...)
    latency = time.time() - start
    return response, latency

# Then calculate percentiles in Python
latencies = [lat for _, lat in results]
p50 = np.percentile(latencies, 50)
p95 = np.percentile(latencies, 95)
p99 = np.percentile(latencies, 99)
```

### 4.6 Dataset Representativeness

**Pitfall:** Synthetic benchmarks don't reflect real workload performance.

**Root Cause:**
- Random data has different characteristics than real prompts
- Prompt length distribution matters
- Tokenizer behavior varies across datasets

**Mitigation Strategy:**

1. **Use ShareGPT as default:**
```python
# Download ShareGPT dataset
dataset_url = "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"

# Sample prompts matching target distribution
def sample_prompts(dataset, target_distribution):
    # Bucket by length
    # Sample from each bucket proportionally
```

2. **Support custom datasets:**
```python
# JSONL format: one prompt per line
# {"prompt": "...", "expected_length": 100}
```

3. **Synthetic fallback with realistic parameters:**
```python
# Use token length distribution from real data
prompt_lengths = np.random.lognormal(mean=5.5, sigma=1.2, size=1000)
# lognormal matches ShareGPT distribution better than uniform
```

**References:** [Red Hat vLLM Tuning Guide](https://developers.redhat.com/articles/2026/03/03/practical-strategies-vllm-performance-tuning)

---

## 5. MVP Scope Recommendation

### Phase 1: Core Infrastructure (Week 1)
**Goal:** Basic end-to-end pipeline working

**Components:**
1. `src/server.py` - VLLMServer lifecycle management
   - Start/stop subprocess
   - Health check polling
   - Basic cleanup
   
2. `src/workloads.py` - Single workload (Throughput)
   - Fixed concurrency
   - Random prompts
   - Request timing
   
3. `src/metrics.py` - Basic metrics collection
   - HTTP scraping of /metrics
   - Parse gauge metrics only
   - Return dict of values
   
4. `src/results.py` - Pydantic models + JSON storage
   - BenchmarkResult model
   - Save to file
   
5. `src/benchmark.py` - BenchmarkRunner orchestrator
   - Run single benchmark
   - Coordinate components
   - Error handling
   
6. `src/cli.py` - Typer CLI
   - `run` command with basic flags
   - Rich output

**Deliverable:** Can run single benchmark and save results
```bash
uv run python -m src.cli run --model Qwen/Qwen2.5-0.5B --workload throughput
```

### Phase 2: Parameter Sweep (Week 2)
**Goal:** Systematic parameter exploration

**Components:**
1. `src/sweep.py` - ParameterSweep class
   - Grid search generation
   - Resume support
   - Progress tracking
   
2. `configs/` - YAML config files
   - Parameter grid definitions
   - Workload configurations
   
3. `src/cli.py` - Add `sweep` command
   - Load config
   - Run sweep
   - Progress bar

**Deliverable:** Run parameter sweeps and save all results
```bash
uv run python -m src.cli sweep --config configs/throughput_sweep.yaml
```

### Phase 3: Analysis & Dashboards (Week 3)
**Goal:** Make sense of results

**Components:**
1. `src/analyzer.py` - Result analysis
   - Load results from directory
   - Identify optimal configs
   - Generate comparison tables
   
2. `dashboards/generator.py` - Grafana dashboard generation
   - grafanalib-based generation
   - Panel templates
   - Output JSON
   
3. `src/cli.py` - Add `analyze` and `dashboard` commands

**Deliverable:** Analyze results and generate dashboards
```bash
uv run python -m src.cli analyze results/2026-04-25/
uv run python -m src.cli dashboard --results results/2026-04-25/ --output dashboard.json
```

### Phase 4: Polish & Extend (Week 4)
**Goal:** Production-ready tool

**Components:**
1. Additional workload profiles (Latency, Mixed, Long-context)
2. Histogram metric parsing
3. Better error handling and logging
4. Comprehensive tests
5. Documentation

**Deliverable:** Production-ready benchmark pipeline

### Out of Scope for MVP
- Real-time Prometheus integration (can add later)
- Distributed execution (run on single machine first)
- Advanced sweep strategies (Bayesian optimization)
- Model quantization benchmarks (focus on FP16 first)
- Multiple model comparison (single model at a time)

---

## 6. Technology Stack Validation

### 6.1 Already in pyproject.toml
- vllm ✅
- prometheus-client ✅ (for parsing, not serving)
- httpx ✅ (async HTTP client)
- typer ✅ (CLI framework)
- pydantic>=2.0 ✅ (data validation)
- pyyaml ✅ (config files)
- rich ✅ (pretty output)

### 6.2 Additional Dependencies to Add

**For metrics parsing:**
```toml
# Optional, only if histogram parsing needed
"prometheus-client",  # Already have it, good
```

**For dashboard generation:**
```toml
"grafanalib",  # Add this
```

**For structured logging:**
```toml
"structlog",  # Add this per CLAUDE.md
```

**For numerical analysis:**
```toml
"numpy",  # For percentile calculations
```

**Updated pyproject.toml:**
```toml
dependencies = [
    "vllm",
    "prometheus-client",
    "httpx",
    "typer",
    "pydantic>=2.0",
    "pyyaml",
    "rich",
    "structlog",  # New
    "grafanalib",  # New
    "numpy",  # New
]
```

---

## 7. Key Implementation Guidelines

### 7.1 Logging Strategy (structlog)

```python
import structlog

# Configure at module level
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer() if production else structlog.dev.ConsoleRenderer(),
    ]
)

logger = structlog.get_logger()

# Usage with context binding
log = logger.bind(run_id=run_id, model=model_name)
log.info("starting_benchmark", config=config)
log.error("benchmark_failed", error=str(e))
```

**References:** [structlog Best Practices](https://www.structlog.org/en/stable/logging-best-practices.html), [structlog Production Guide](https://medium.com/@dhruvshirar/structured-logging-in-python-a-practical-guide-for-production-systems-9659f461fa93)

### 7.2 Error Handling Pattern

```python
from typing import TypeVar, Callable
from functools import wraps

T = TypeVar('T')

def with_cleanup(cleanup_fn: Callable):
    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @wraps(fn)
        async def wrapper(*args, **kwargs) -> T:
            try:
                return await fn(*args, **kwargs)
            except Exception as e:
                logger.error("operation_failed", error=str(e))
                raise
            finally:
                await cleanup_fn()
        return wrapper
    return decorator

@with_cleanup(cleanup_fn=cleanup_gpu)
async def run_benchmark(...):
    # Guaranteed cleanup even on error
```

### 7.3 Type Safety

```python
# Use Pydantic for validation
class ServerConfig(BaseModel):
    tensor_parallel_size: int = Field(ge=1, le=8)
    gpu_memory_utilization: float = Field(ge=0.1, le=0.99)
    max_num_seqs: int = Field(ge=1)
    
    @field_validator('tensor_parallel_size')
    def validate_tp_size(cls, v):
        if v not in [1, 2, 4, 8]:
            raise ValueError("TP size must be power of 2 up to 8")
        return v

# Type hints everywhere
async def run_benchmark(
    model: str,
    config: ServerConfig,
    workload: WorkloadProfile,
) -> BenchmarkResult:
    ...
```

---

## 8. Testing Strategy

### 8.1 Unit Tests
```python
# tests/test_server.py
@pytest.mark.asyncio
async def test_server_lifecycle():
    # Mock subprocess
    # Test start/stop/cleanup
    
# tests/test_metrics.py
def test_prometheus_parser():
    # Test with sample Prometheus output
    
# tests/test_sweep.py
def test_grid_generation():
    # Test parameter combinations
```

### 8.2 Integration Tests
```python
# tests/test_benchmark.py
@pytest.mark.integration
@pytest.mark.slow
async def test_end_to_end_benchmark():
    # Use Qwen/Qwen2.5-0.5B
    # Short duration
    # Verify result structure
```

### 8.3 Mocking Strategy
```python
# Use pytest-mock for subprocess mocking
def test_server_start(mocker):
    mock_popen = mocker.patch('subprocess.Popen')
    mock_httpx = mocker.patch('httpx.AsyncClient')
    # Test without actually starting vLLM
```

---

## 9. Sources

### vLLM Benchmarking
- [vLLM Parameter Sweeps Documentation](https://docs.vllm.ai/en/latest/benchmarking/sweeps/)
- [vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)
- [vLLM benchmark_serving.py Source](https://github.com/vllm-project/vllm/blob/main/benchmarks/benchmark_serving.py)
- [Red Hat: Practical Strategies for vLLM Performance Tuning](https://developers.redhat.com/articles/2026/03/03/practical-strategies-vllm-performance-tuning)
- [MorphLLM: vLLM Benchmarks Guide](https://www.morphllm.com/vllm-benchmarks)
- [Medium: Benchmarking vLLM Inference Performance](https://medium.com/@kimdoil1211/benchmarking-vllm-inference-performance-measuring-latency-throughput-and-more-1dba830c5444)

### vLLM Prometheus Metrics
- [vLLM Metrics Design Documentation](https://docs.vllm.ai/en/stable/design/metrics/)
- [vLLM Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/)
- [vLLM Prometheus and Grafana Example](https://docs.vllm.ai/en/v0.7.2/getting_started/examples/prometheus_grafana.html)
- [NVIDIA: vLLM Prometheus Metrics](https://docs.nvidia.com/dynamo/latest/backends/vllm/prometheus.html)
- [Medium: Building Production-Ready Observability for vLLM](https://medium.com/ibm-data-ai/building-production-ready-observability-for-vllm-a2f4924d3949)

### vLLM Server Lifecycle
- [vLLM API Server Source Code](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/api_server.py)
- [vLLM Health Check Issue #6073](https://github.com/vllm-project/vllm/issues/6073)
- [NVIDIA Triton: vLLM Health Check Documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/vllm_backend/docs/health_check.html)
- [vLLM Quickstart Guide](https://docs.vllm.ai/en/latest/getting_started/quickstart/)

### GPU Memory Management
- [vLLM Conserving Memory Documentation](https://docs.vllm.ai/en/latest/configuration/conserving_memory/)
- [vLLM GPU Memory Cleanup Issue #3874](https://github.com/vllm-project/vllm/issues/3874)
- [vLLM GPU Memory Utilization Configuration](https://docs.vllm.ai/projects/vllm-omni/en/stable/configuration/gpu_memory_utilization/)
- [DigitalOcean: How to Choose the Right GPU for vLLM](https://www.digitalocean.com/community/conceptual-articles/vllm-gpu-sizing-configuration-guide)

### Parameter Sweep Patterns
- [Grid.ai: Hyperparameter Sweeps Guide](https://www.grid.ai/hyperparameter-sweeps-important-to-production-ml/)
- [Medium: Smarter Parameter Sweeps](https://medium.com/rants-on-machine-learning/smarter-parameter-sweeps-or-why-grid-search-is-plain-stupid-c17d97a0e881)
- [Weights & Biases: Hyperparameter Optimization](https://docs.wandb.ai/models/tutorials/sweeps)
- [pedro.ai: Reproducible ML and Parameter Sweeps](https://www.pedro.ai/blog/2020/03/24/reproducible-ml-and-parameter-sweeps/)

### Grafana Dashboard Generation
- [grafanalib GitHub Repository](https://github.com/weaveworks/grafanalib)
- [grafanalib Getting Started Documentation](https://grafanalib.readthedocs.io/en/stable/getting-started.html)
- [OneUpTime: How to Create Grafana Dashboard JSON Model](https://oneuptime.com/blog/post/2026-01-30-grafana-dashboard-json-model/view)
- [Grafana Labs: How to Configure Grafana as Code](https://grafana.com/blog/2020/02/26/how-to-configure-grafana-as-code/)
- [grafana_dashboard_python GitHub Repository](https://github.com/fzyzcjy/grafana_dashboard_python)

### Python Best Practices
- [structlog Logging Best Practices](https://www.structlog.org/en/stable/logging-best-practices.html)
- [Better Stack: Comprehensive Guide to Python Logging with Structlog](https://betterstack.com/community/guides/logging/structlog/)
- [Medium: Structured Logging in Python (2026)](https://medium.com/@dhruvshirar/structured-logging-in-python-a-practical-guide-for-production-systems-9659f461fa93)
- [Better Stack: Python Monitoring with Prometheus](https://betterstack.com/community/guides/monitoring/prometheus-python-metrics/)
- [httpx-metrics GitHub Repository](https://github.com/karpetrosyan/httpx-metrics)
- [prometheus-async GitHub Repository](https://github.com/hynek/prometheus-async)

---

## 10. Conclusion

This research provides a comprehensive foundation for building the vLLM Benchmark Pipeline. The key recommendations are:

1. **Start simple with MVP Phase 1** - Get basic benchmarking working before adding complexity
2. **Use subprocess + async for server lifecycle** - Most reliable approach
3. **Scrape /metrics directly with httpx** - Simpler than running separate Prometheus
4. **Focus on gauge metrics initially** - Easier to parse than histograms
5. **Use grafanalib for dashboards** - Python-native, type-safe approach
6. **Implement aggressive GPU cleanup** - Critical for reliable parameter sweeps
7. **Support resume for long sweeps** - Save results incrementally
8. **Warm up servers properly** - Don't trust /health endpoint alone

The phased approach allows for incremental development while ensuring each phase delivers value. The project can be completed in 4 weeks following this plan.
