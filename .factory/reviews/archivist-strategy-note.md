# Archivist: Strategy Record (CEO Approved)

**Date:** 2026-04-25  
**Project:** vLLM Benchmark Pipeline  
**Status:** PLAN APPROVED - Ready for Phase 1 Implementation

---

## Build Plan Summary

**Timeline:** ~4 weeks  
**Structure:** 5 sequential phases, one PR per phase  
**Total Scope:** ~80 developer-days effort

### Phases Overview

| Phase | Title | Key Work | Dependencies |
|-------|-------|----------|--------------|
| 1 | Core Infrastructure | Pydantic models, server lifecycle, metrics HTTP scraping, structlog, CLI skeleton | None |
| 2 | Workload Profiles | 4 workload implementations (throughput, latency, mixed, long-context), full BenchmarkRunner, tests | Phase 1 |
| 3 | Parameter Sweep | Grid search, YAML config loading, resume support, sweep CLI command | Phase 2 |
| 4 | Analyzer + Dashboard | Result analysis, optimal config identification, Grafana dashboard generation | Phase 3 |
| 5 | Polish + Eval | Comprehensive tests, lint/type fixes, docstrings, eval score >= 0.7 | Phase 4 |

---

## Key Technical Decisions

- **Server Lifecycle:** subprocess.Popen + async context managers (`async with`)
- **Metrics Collection:** HTTP scraping of `/metrics` endpoint with httpx.AsyncClient
- **Config & Results:** Pydantic v2 models with save/load to JSON
- **Logging:** structlog with context binding (run_id, model, config)
- **Workloads:** Protocol-based design for extensibility (structural typing)
- **Parameter Sweep:** Grid search via itertools.product, config hashing (SHA256) for resume
- **Dashboards:** grafanalib for type-safe Python-based generation
- **GPU Cleanup:** Aggressive (SIGTERM → SIGKILL, torch.cuda.empty_cache)

---

## CEO-Approved Notes for Builder

### Critical Fixes (Phase 1)
1. **Eval Coverage:** Fix `eval/score.py` immediately — change `--cov=vllm_bench_factory` to `--cov=src`
2. **Structlog + NumPy:** Add to pyproject.toml dependencies in Phase 1
3. **CLI Module Structure:** Create `src/cli.py` with Typer app callable so `python -m src.cli` works

### MVP Simplifications
- **Skip ShareGPT for MVP:** Phase 2 originally included `datasets.py` for ShareGPT downloading. Skip this — use synthetic/random prompts instead. ShareGPT can be added later.
- **Do NOT modify README.md** (read-only per factory scope)

### Testing Approach
- Since GPU access may be limited during build, focus on **structural correctness** with good mocks in tests
- Phase 1 BenchmarkRunner should be minimal — full workload integration deferred to Phase 2

---

## Acceptance Criteria (Overall Success)

- [ ] All 5 phases completed with all acceptance criteria met
- [ ] Eval score >= 0.7: `python eval/score.py`
- [ ] Full workflow: `run` → `sweep` → `analyze` → `dashboard`
- [ ] Type-safe: `uv run mypy src/` passes
- [ ] Lint-free: `uv run ruff check .` passes
- [ ] Test coverage >= 80%: `uv run pytest --cov=src --cov-report=term-missing`
- [ ] GPU memory management reliable across long sweeps
- [ ] All docstrings present
- [ ] Error handling robust and logging comprehensive

---

## Phase Sequencing

```
Phase 1 ✓ (foundation)
  ↓
Phase 2 (features)
  ↓
Phase 3 (sweep engine)
  ↓
Phase 4 (analysis & dashboards)
  ↓
Phase 5 (polish & eval)
```

Each phase must complete before next begins.

---

## Effort Breakdown

- Phase 1: 3-4 days
- Phase 2: 4-5 days
- Phase 3: 3-4 days
- Phase 4: 3-4 days
- Phase 5: 2-3 days

---

**Next Step:** Builder implements Phase 1 per `current.md` specification.
