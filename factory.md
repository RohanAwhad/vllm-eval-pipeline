# Factory Configuration

## Goal
Build an automated evaluation pipeline that benchmarks vLLM serving configurations across multiple workload profiles (throughput, latency, mixed), integrates Prometheus metrics collection, creates Grafana-compatible dashboards, and identifies optimal serving parameters for specific use cases on H100 GPUs.

## Scope
### Modifiable
- src/**/*.py
- tests/**/*.py
- configs/**/*.yaml
- configs/**/*.json
- dashboards/**/*.json
- scripts/**/*.sh
- scripts/**/*.py
- eval/**/*.py
- pyproject.toml

### Read-only
- README.md
- factory.md
- .factory/**
- docs/**

## Guards
- Do not delete existing tests
- Do not hardcode API keys, tokens, or credentials
- Do not modify files outside the declared scope
- Do not remove Prometheus metrics collection once added
- Do not break the CLI interface once established
- Keep all benchmark results reproducible (seeded where applicable)

## Eval
### Command
```bash
python eval/score.py
```

### Threshold
0.7

## Target Branch
main

## Hypothesis Budget
- min_growth: 2
- min_fix: 1
- max_total: 7

## Smoke Test
```bash
python -c "from src.benchmark import BenchmarkRunner; print('smoke OK')"
```

## Constraints
- Use CUDA_VISIBLE_DEVICES=4,5,6,7 for all GPU operations
- Target vLLM as the serving backend
- Use prometheus_client for metrics exposition
- Keep configs as YAML files for readability
- Structure code for easy extension to new workload profiles
- All benchmarks must be runnable via a single CLI entrypoint
- Store benchmark results as structured JSON for downstream analysis
