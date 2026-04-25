# Research Archive Note — vLLM Benchmark Pipeline

**Date:** 2026-04-25  
**Researcher:** Claude (Research Agent)  
**CEO Verdict:** PROCEED

## Key Technical Findings

### Architecture Decisions
- **Server Lifecycle:** subprocess.Popen + async health checks (not vLLM Python API)
- **Metrics Collection:** Direct HTTP scraping of `/metrics` endpoint with httpx
- **Dashboard Generation:** grafanalib (Python library, type-safe, dashboards-as-code)
- **Data Models:** Pydantic v2 for configs and results
- **Logging:** structlog for structured observability
- **Workloads:** Protocol-based design for throughput/latency/mixed profiles

### Critical Metrics
- `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:num_requests_swapped` (load)
- `vllm:avg_prompt_throughput_toks_per_s`, `vllm:avg_generation_throughput_toks_per_s` (throughput)
- `vllm:gpu_cache_usage_perc` (memory pressure)
- `vllm:e2e_request_latency_seconds` (latency distribution)

### MVP Phasing
1. **Phase 1 (Core Infra):** Server lifecycle + single throughput workload + gauge metrics + CLI
2. **Phase 2 (Sweep):** Parameter sweeps with resume, YAML configs
3. **Phase 3 (Analysis):** Result aggregation, optimal config identification, dashboard generation
4. **Phase 4 (Polish):** Additional workloads, histogram parsing, comprehensive tests

## Identified Risks & Mitigations

| Risk | Root Cause | Mitigation |
|------|-----------|-----------|
| GPU memory fragmentation | CUDA graphs allocate persistent memory; Ray workers hold references | Use `enforce_eager=True` during sweeps; aggressive cleanup with `torch.cuda.empty_cache()` and `ray.shutdown()`; monitor baseline before each run |
| Server not ready despite /health | /health returns 200 before model loads; first request fails | Multi-stage checks: /health → /v1/models → warmup request → verify metrics endpoint |
| Metrics timing skew | Cold start effects (30-60s), GPU frequency scaling, KV cache warmup | Three-phase runs: warmup (discard) → measurement (collect) → cooldown; detect steady-state via throughput variance |
| Sweep time explosion | 8 params × 4 values each = 65k configs × 5min = 228 days | Hierarchical search (coarse → fine); random sampling for large spaces; early stopping; distributed execution on different GPU sets |

## Dependencies to Add
- `grafanalib` — dashboard generation
- `structlog` — structured logging
- `numpy` — percentile calculations

## Implementation Priorities
1. **Context managers** for server lifecycle (guaranteed cleanup)
2. **Request-level timing** instead of parsing Prometheus histograms (simpler, more accurate)
3. **Incremental result storage** with config hash for resume capability
4. **Multi-stage health checks** before considering server ready

## References Cited
40+ authoritative sources including vLLM docs, Prometheus client library, grafanalib repository, Red Hat tuning guides, and production observability patterns.

---

**Summary:** Comprehensive research establishes a clear path to production. Subprocess-based architecture with async patterns, direct metrics scraping, and phased MVP approach mitigate identified risks. Ready for Strategist to create implementation phases.
