# vLLM Benchmark Pipeline - Build Plan

**Date:** 2026-04-25
**Project:** vLLM Benchmark Factory
**Status:** Ready for CEO Approval

---

## Overview

This phased build plan transforms the vLLM Benchmark Pipeline from a stub implementation to a production-ready automated benchmark orchestration system. The plan is structured as 5 distinct phases, each representing one PR's worth of work with clear acceptance criteria and dependencies.

**Total Estimated Timeline:** 4 weeks (CEO can adjust based on priority)

---

## Phase 1: Core Infrastructure

**Title:** Core Infrastructure - Pydantic Models, Server Lifecycle, Basic Metrics, Logging

**Description:** Build the foundational components that all other phases depend on. This includes Pydantic models for type-safe configuration and results, vLLM server lifecycle management with subprocess + async context managers, basic Prometheus metrics collection via HTTP scraping, structlog setup for observability, and a CLI skeleton with the `run` command.

**Dependencies:** None (foundation phase)

### Files to Create

1. **`src/config.py`**
   - `ServerConfig` - Pydantic model for vLLM server parameters (tensor_parallel_size, max_num_seqs, gpu_memory_utilization, enforce_eager, enable_chunked_prefill, max_model_len)
   - `BenchmarkConfig` - overall benchmark configuration (model, duration, warmup_duration)
   - Field validators for parameter ranges (e.g., TP size must be power of 2, GPU util 0.1-0.99)

2. **`src/results.py`**
   - `BenchmarkMetrics` - Pydantic model for collected metrics (throughput_tps, latency_p50_ms, latency_p95_ms, latency_p99_ms, ttft_p50_ms, ttft_p95_ms, gpu_cache_usage_avg, gpu_memory_peak_gb)
   - `BenchmarkResult` - complete result model (run_id UUID, timestamp, model, config, workload, metrics, duration_seconds)
   - `save()` method to write JSON to file
   - `load()` classmethod to read from file
   - Result directory structure: `results/{date}/{workload}/{config_hash}.json`

3. **`src/server.py`**
   - `VLLMServer` - async context manager for vLLM server lifecycle
   - `__aenter__()` - start subprocess with Popen, poll /health endpoint, send warmup request
   - `__aexit__()` - SIGTERM with timeout, SIGKILL fallback, GPU cleanup (torch.cuda.empty_cache)
   - `wait_for_health()` - poll /health endpoint with exponential backoff (120s timeout)
   - `send_warmup_request()` - verify server is truly ready
   - Set CUDA_VISIBLE_DEVICES=4,5,6,7 in environment

4. **`src/metrics.py`**
   - `MetricsCollector` - HTTP-based Prometheus metrics scraper
   - `scrape()` - async GET /metrics, parse Prometheus text format for gauge metrics
   - Focus on vllm: prefixed metrics (num_requests_running, avg_generation_throughput_toks_per_s, gpu_cache_usage_perc)
   - Return dict[str, float]
   - Use httpx.AsyncClient

5. **`src/logging.py`**
   - Configure structlog with timestamper, ConsoleRenderer for dev, JSONRenderer for production
   - `get_logger()` helper function
   - Bind context (run_id, model, config) to logger

### Files to Modify

1. **`src/benchmark.py`**
   - Implement `BenchmarkRunner.run()` method
   - Orchestrate: start server → warmup phase → measurement phase → cleanup
   - Collect metrics at 5-second intervals during measurement phase
   - Aggregate metrics to P50/P95/P99 for latencies
   - Return BenchmarkResult
   - Error handling with guaranteed cleanup

2. **`src/cli.py`**
   - Create Typer app
   - `run` command with flags: --model, --tensor-parallel-size, --max-num-seqs, --gpu-memory-utilization, --workload (default: throughput), --duration (default: 300)
   - Rich output formatting (progress bars, tables)
   - Save result to JSON file

3. **`pyproject.toml`**
   - Add dependencies: structlog, numpy
   - Already has: vllm, prometheus-client, httpx, typer, pydantic>=2.0, pyyaml, rich

### Acceptance Criteria

- [ ] `uv run python -m src.cli run --model Qwen/Qwen2.5-0.5B --duration 60` completes successfully
- [ ] Server starts, health check passes, warmup request succeeds
- [ ] Metrics collected at 5s intervals for 60s measurement phase
- [ ] Result saved to `results/{date}/throughput/{hash}.json` with valid schema
- [ ] GPU memory cleaned up after run (verify with nvidia-smi)
- [ ] Logs use structlog with structured context (run_id, model)
- [ ] `uv run mypy src/` passes with no type errors
- [ ] `uv run ruff check .` passes with no lint errors
- [ ] Smoke test passes: `python -c "from src.benchmark import BenchmarkRunner; print('smoke OK')"`

---

## Phase 2: Workload Profiles + Complete BenchmarkRunner

**Title:** Workload Profiles + Request Generation + End-to-End Orchestration

**Description:** Implement the four workload profiles (throughput, latency, mixed, long-context) with realistic request generation patterns. Wire up BenchmarkRunner to fully orchestrate server + workload + metrics + results. Add comprehensive unit and integration tests.

**Dependencies:** Phase 1 (requires server lifecycle, metrics collection, result storage)

### Files to Create

1. **`src/workloads.py`**
   - `WorkloadProfile` - Protocol (structural typing) with `generate_requests()` and `get_metrics_of_interest()`
   - `ThroughputWorkload` - high concurrency (64), measure tokens/sec
   - `LatencyWorkload` - low concurrency (1-8), sequential requests, measure P50/P95/P99
   - `MixedWorkload` - Poisson arrival process, varying prompt lengths
   - `LongContextWorkload` - 8K-32K token prompts, test KV cache
   - Each workload: async request generation with httpx, use asyncio.Semaphore for concurrency control
   - Track per-request latency, TTFT, tokens generated

2. **`src/datasets.py`**
   - `load_sharegpt_dataset()` - download and sample ShareGPT prompts
   - `generate_random_prompts()` - fallback for quick tests
   - `sample_by_length_distribution()` - bucket prompts by length, sample proportionally

3. **`tests/test_server.py`**
   - Unit tests for VLLMServer lifecycle (mock subprocess)
   - Test health check polling with failures
   - Test cleanup on error (SIGTERM → SIGKILL)

4. **`tests/test_metrics.py`**
   - Unit tests for MetricsCollector parsing
   - Test with sample Prometheus text output
   - Test handling of missing/malformed metrics

5. **`tests/test_workloads.py`**
   - Unit tests for each workload profile
   - Test request generation patterns
   - Test concurrency control with mocked HTTP client

6. **`tests/test_benchmark.py`**
   - Integration test: end-to-end benchmark with Qwen/Qwen2.5-0.5B
   - Short duration (60s), verify result structure
   - Mark as @pytest.mark.integration @pytest.mark.slow

### Files to Modify

1. **`src/benchmark.py`**
   - Extend `BenchmarkRunner.run()` to accept WorkloadProfile
   - Coordinate workload execution during measurement phase
   - Collect per-request metrics from workload
   - Merge with Prometheus metrics from MetricsCollector
   - Calculate aggregated metrics (P50/P95/P99)

2. **`src/cli.py`**
   - Update `run` command to instantiate correct WorkloadProfile based on --workload flag
   - Add workload-specific flags: --concurrency, --request-rate, --prompt-length

3. **`pyproject.toml`**
   - Ensure dev dependencies include: pytest, pytest-asyncio, pytest-mock

### Acceptance Criteria

- [ ] All 4 workload profiles implemented and tested
- [ ] `uv run python -m src.cli run --workload throughput --duration 60` completes
- [ ] `uv run python -m src.cli run --workload latency --duration 60` completes
- [ ] `uv run python -m src.cli run --workload mixed --duration 60` completes
- [ ] `uv run python -m src.cli run --workload long-context --duration 60` completes
- [ ] Per-request metrics (latency, TTFT) collected and aggregated
- [ ] BenchmarkResult contains workload-specific metrics
- [ ] Unit tests pass: `uv run pytest tests/test_server.py tests/test_metrics.py tests/test_workloads.py -v`
- [ ] Integration test passes: `uv run pytest tests/test_benchmark.py -v`
- [ ] Test coverage >= 70%: `uv run pytest --cov=src --cov-report=term-missing`

---

## Phase 3: Parameter Sweep Engine

**Title:** Grid Search, YAML Config Loading, Resume Support, Sweep CLI Command

**Description:** Implement the parameter sweep engine with grid search and random sampling support. Add YAML config file loading for parameter grids. Implement resume capability to skip completed configs. Add `sweep` CLI command with progress tracking and dry-run mode.

**Dependencies:** Phase 2 (requires working BenchmarkRunner with all workloads)

### Files to Create

1. **`src/sweep.py`**
   - `ParameterSweep` - grid search generator using itertools.product
   - `generate_configs()` - yield Cartesian product of parameter grid
   - `config_hash()` - deterministic hash for idempotency (SHA256 of sorted JSON)
   - `is_completed()` - check if result file exists
   - `random_sample()` - support random sampling for large parameter spaces
   - `estimate_duration()` - estimate total sweep time
   - Resume support: skip configs with existing results

2. **`configs/throughput_sweep.yaml`**
   - Example parameter grid for throughput workload
   - Parameters: tensor_parallel_size [1, 2, 4], max_num_seqs [32, 64, 128], gpu_memory_utilization [0.85, 0.90, 0.95]

3. **`configs/latency_sweep.yaml`**
   - Example parameter grid for latency workload
   - Parameters: enforce_eager [true, false], enable_chunked_prefill [true, false], max_num_seqs [32, 64]

4. **`tests/test_sweep.py`**
   - Unit tests for grid generation (verify Cartesian product)
   - Test config hashing (deterministic, collision-resistant)
   - Test resume logic (skip existing results)
   - Test random sampling (verify count, no duplicates)

### Files to Modify

1. **`src/cli.py`**
   - Add `sweep` command
   - Flags: --config (YAML path), --workload, --dry-run, --resume (default: true), --random-samples (int, optional)
   - Rich progress bar showing completed/total configs
   - Display estimated time remaining
   - Save results incrementally (after each config completes)

2. **`src/benchmark.py`**
   - Add `BenchmarkRunner.run_sweep()` method
   - Iterate over configs from ParameterSweep
   - For each config: run benchmark, save result, update progress
   - Error handling: log failure, continue to next config

### Acceptance Criteria

- [ ] `uv run python -m src.cli sweep --config configs/throughput_sweep.yaml --dry-run` shows all configs
- [ ] `uv run python -m src.cli sweep --config configs/throughput_sweep.yaml --duration 60` completes full sweep
- [ ] Resume works: interrupted sweep continues from last completed config
- [ ] Results saved incrementally: `results/{date}/{workload}/{hash}.json` for each config
- [ ] Progress bar shows completed/total configs with ETA
- [ ] Random sampling works: `--random-samples 10` runs only 10 configs
- [ ] Config hash is deterministic: same config → same hash across runs
- [ ] Unit tests pass: `uv run pytest tests/test_sweep.py -v`
- [ ] Example YAML configs provided and documented

---

## Phase 4: Analyzer + Dashboard Generator

**Title:** Result Analysis, Optimal Config Identification, Grafana Dashboard Generation

**Description:** Implement result analyzer to load and analyze benchmark results from directories. Identify optimal configurations based on different optimization objectives (max throughput, min latency P95, best throughput-latency tradeoff). Generate Grafana dashboards programmatically using grafanalib. Add `analyze` and `dashboard` CLI commands.

**Dependencies:** Phase 3 (requires completed sweep results to analyze)

### Files to Create

1. **`src/analyzer.py`**
   - `ResultAnalyzer` - load results from directory, filter by workload/date
   - `load_results()` - read all JSON files from results directory
   - `find_optimal_config()` - identify best config for given objective (max_throughput, min_p95_latency, balanced)
   - `generate_comparison_table()` - Rich table comparing top N configs
   - `pareto_frontier()` - multi-objective optimization (throughput vs latency)
   - `aggregate_by_parameter()` - group results by single parameter, show trends

2. **`dashboards/generator.py`**
   - `generate_benchmark_dashboard()` - create Grafana dashboard using grafanalib
   - Panel types: TimeSeries (throughput over time), Gauge (GPU cache usage), Table (parameter comparison), Heatmap (latency distribution)
   - `save_dashboard_json()` - write dashboard JSON to file
   - Template variables for model, workload, date range

3. **`dashboards/templates.py`**
   - Reusable panel templates (throughput panel, latency panel, cache panel)
   - Color schemes and thresholds
   - Layout helpers (GridPos management)

4. **`tests/test_analyzer.py`**
   - Unit tests for result loading
   - Test optimal config identification with sample results
   - Test Pareto frontier calculation
   - Test comparison table generation

5. **`tests/test_dashboard.py`**
   - Unit tests for dashboard generation
   - Verify JSON structure is valid Grafana format
   - Test panel creation and layout

### Files to Modify

1. **`src/cli.py`**
   - Add `analyze` command
   - Flags: --results-dir, --workload, --objective (max_throughput | min_latency | balanced), --top-n (default: 10)
   - Display Rich table with top configs
   - Add `dashboard` command
   - Flags: --results-dir, --output (JSON path), --model, --datasource (default: Prometheus)
   - Generate and save Grafana dashboard JSON

2. **`pyproject.toml`**
   - Add dependency: grafanalib

### Acceptance Criteria

- [ ] `uv run python -m src.cli analyze results/{date}/throughput/ --objective max_throughput` shows top 10 configs
- [ ] `uv run python -m src.cli analyze results/{date}/latency/ --objective min_latency` shows lowest P95 latency
- [ ] Comparison table includes: config params, throughput, P95 latency, GPU cache usage
- [ ] Pareto frontier identifies configs on throughput-latency tradeoff curve
- [ ] `uv run python -m src.cli dashboard --results-dir results/{date}/ --output dashboard.json` generates valid JSON
- [ ] Dashboard JSON can be imported into Grafana (manual verification)
- [ ] Dashboard includes: throughput panel, latency panel, cache usage panel, parameter comparison table
- [ ] Unit tests pass: `uv run pytest tests/test_analyzer.py tests/test_dashboard.py -v`
- [ ] grafanalib dependency added to pyproject.toml

---

## Phase 5: Polish, Testing, and Eval Compliance

**Title:** Comprehensive Testing, Lint/Type Fixes, Documentation, Eval Score Passing

**Description:** Final polish phase to ensure production readiness. Add comprehensive test coverage across all modules. Fix any remaining lint or type errors. Ensure eval script passes (threshold 0.7). Add docstrings and inline documentation. Verify all acceptance criteria from prior phases.

**Dependencies:** Phase 4 (all features implemented)

### Files to Create

1. **`tests/test_config.py`**
   - Unit tests for Pydantic models
   - Test field validators (e.g., invalid TP size raises ValueError)
   - Test model serialization/deserialization

2. **`tests/test_results.py`**
   - Unit tests for BenchmarkResult save/load
   - Test directory structure creation
   - Test JSON schema validation

3. **`tests/test_integration_sweep.py`**
   - Integration test: full sweep with small config (2-3 configs)
   - Verify all results saved correctly
   - Test resume after simulated interruption

4. **`tests/test_cli.py`**
   - CLI integration tests using Typer CliRunner
   - Test all commands with various flags
   - Test error handling (invalid flags, missing files)

### Files to Modify

1. **All `src/**/*.py` files**
   - Add comprehensive docstrings (Google style)
   - Add type hints where missing
   - Fix any mypy errors
   - Fix any ruff lint warnings
   - Add inline comments for complex logic

2. **`src/logging.py`**
   - Enhance error logging with stack traces
   - Add performance logging (timing for each benchmark phase)

3. **`src/benchmark.py`**
   - Add defensive error handling for all external calls (subprocess, HTTP)
   - Add timeout guards (prevent hanging)
   - Improve GPU cleanup robustness (verify memory released)

4. **`eval/score.py`**
   - Verify eval criteria match implementation
   - Fix coverage measurement: change `--cov=vllm_bench_factory` to `--cov=src`
   - Ensure eval score >= 0.7

5. **`README.md`** (read-only, but verify it's accurate)
   - Ensure examples match actual CLI
   - Verify architecture diagram matches implementation

### Acceptance Criteria

- [ ] All unit tests pass: `uv run pytest tests/ -v`
- [ ] All integration tests pass: `uv run pytest tests/ -m integration -v`
- [ ] Test coverage >= 80%: `uv run pytest --cov=src --cov-report=term-missing`
- [ ] No type errors: `uv run mypy src/` passes
- [ ] No lint errors: `uv run ruff check .` passes
- [ ] Eval score >= 0.7: `python eval/score.py` passes
- [ ] Smoke test passes: `python -c "from src.benchmark import BenchmarkRunner; print('smoke OK')"`
- [ ] Full end-to-end test: sweep → analyze → dashboard works with real vLLM
- [ ] All docstrings present (verify with `ruff check --select D`)
- [ ] GPU memory cleanup verified (no leaks between runs)
- [ ] Error messages are clear and actionable
- [ ] CLI help text is comprehensive: `uv run python -m src.cli --help`

---

## Phase Sequencing and Dependencies

```
Phase 1: Core Infrastructure
    ↓
Phase 2: Workload Profiles + BenchmarkRunner
    ↓
Phase 3: Parameter Sweep Engine
    ↓
Phase 4: Analyzer + Dashboard Generator
    ↓
Phase 5: Polish + Testing + Eval Compliance
```

Each phase must be completed and its acceptance criteria met before proceeding to the next phase.

---

## Key Technical Decisions (from Research)

1. **Server Lifecycle:** subprocess.Popen with async context managers
2. **Metrics Collection:** Direct HTTP scraping of /metrics endpoint with httpx
3. **Workload Patterns:** Protocol-based design for extensibility
4. **Parameter Sweep:** Grid search with itertools.product, config hashing for resume
5. **Dashboard Generation:** grafanalib for type-safe Python-based generation
6. **Result Storage:** Structured JSON with Pydantic models
7. **Logging:** structlog with context binding for observability
8. **GPU Cleanup:** Aggressive cleanup between runs (SIGTERM → SIGKILL, torch.cuda.empty_cache)

---

## Success Criteria (Overall)

- [ ] All 5 phases completed with acceptance criteria met
- [ ] Eval score >= 0.7
- [ ] Full workflow works: `run` → `sweep` → `analyze` → `dashboard`
- [ ] Production-ready error handling and logging
- [ ] Comprehensive test coverage (>= 80%)
- [ ] Type-safe codebase (mypy passes)
- [ ] Lint-free codebase (ruff passes)
- [ ] GPU memory management reliable across long sweeps
- [ ] Documentation complete (docstrings, README, CLI help)

---

## Next Steps

1. CEO reviews this build plan
2. If approved, Builder agent implements Phase 1
3. After Phase 1 PR merged, proceed to Phase 2
4. Continue sequentially through all phases
5. Final eval and delivery after Phase 5

---

## Estimated Effort

- Phase 1: 3-4 days
- Phase 2: 4-5 days
- Phase 3: 3-4 days
- Phase 4: 3-4 days
- Phase 5: 2-3 days

**Total: ~4 weeks** (adjust based on CEO priority and resource availability)
