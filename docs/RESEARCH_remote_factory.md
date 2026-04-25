# Remote Factory — Deep Research Report

> Generated: 2026-04-25 | Sources: 7 codebase exploration agents (4 breadth + 3 deep dive)

## TL;DR

- **remote-factory** is an autonomous software evolution framework powered by Claude Code — a CEO agent spawns 7 specialist agents (Researcher, Strategist, Builder, Reviewer, Evaluator, Archivist) to run measured experiments on any codebase, keeping only changes that improve a composite eval score.
- Configuration is via a `factory.md` markdown file that defines Goal, Scope, Guards, Eval command/threshold, and optional project-specific eval dimensions.
- Three-tier eval system: **Hygiene** (6 mandatory: tests, lint, type_check, coverage, guard_patterns, config_parser) + **Growth** (5 mandatory: capability_surface, experiment_diversity, observability, research_grounding, factory_effectiveness) + **Project** (user-defined custom dimensions).
- ACE (Autonomous Context Engineering) makes agents self-improving — playbooks evolve from experiment outcomes, so agents get sharper at the specific kinds of changes that work for *your* codebase.
- 36+ CLI commands, 878 tests, 5-state project FSM, FEEC hypothesis prioritization (Fix > Exploit > Explore > Combine), crash-resilient checkpointing, Obsidian vault integration for cross-project memory.

---

## Overview

remote-factory is a domain-agnostic multi-agent system that autonomously improves software projects. It works by running a continuous loop: observe the project state, generate hypotheses for improvement, implement changes on feature branches, evaluate changes against a composite score, and keep only those that pass a quality threshold. Changes that fail are reverted automatically.

The system is built on three layers:
1. **Python CLI** (`factory/cli.py`) — 30+ pure tool commands that don't make decisions
2. **CEO Agent** (`factory/agents/prompts/ceo.md`, 47KB) — A Claude Code agent that orchestrates the full workflow, makes keep/revert decisions, and enforces mandatory archival
3. **Specialist Agents** (7 roles) — Separate Claude Code subprocesses spawned by the CEO for research, strategy, implementation, review, evaluation, and archival

The factory detects one of 5 project states and routes to the appropriate mode (build, discover, improve, or meta), making it work for both greenfield projects and existing codebases.

**Source:** `external_libs/remote-factory/` — Python 3.11+, Pydantic v2, async-first, structlog, strict typing throughout.

---

## Key Findings

### 1. Five-State Project Lifecycle

The factory uses a finite state machine to determine what to do with a project.

**States** (`factory/models.py:15-22`):

| State | Condition | Auto-detected Mode |
|-------|-----------|-------------------|
| `NO_REPO` | No `.git` directory | `build` |
| `REPO_INCOMPLETE` | Has git, open plan/implementation GitHub issues | `build` |
| `NO_FACTORY` | Has git, no `.factory/` setup | `discover` |
| `EVALS_PENDING_REVIEW` | `.factory/eval_profile.json` exists, `human_reviewed=false` | `discover` |
| `HAS_FACTORY` | `.factory/config.json` exists | `improve` |

**Detection logic** (`factory/state.py:56-88`):
1. Path has `.git`? No → `NO_REPO`
2. `eval_profile.json` with `human_reviewed=false`? → `EVALS_PENDING_REVIEW`
3. `config.json` exists? → `HAS_FACTORY`
4. Open plan issues on GitHub? → `REPO_INCOMPLETE`
5. Default → `NO_FACTORY`

---

### 2. The Seven Specialist Agents

Each agent is a separate Claude Code subprocess with a dedicated prompt (markdown file). Prompts are resolved via two-tier lookup: project override (`.factory/agents/<role>.md`) takes precedence over factory default (`factory/agents/prompts/<role>.md`). ACE playbooks auto-inject on top.

**Invocation** (`factory/agents/runner.py:63-131`):
```bash
# CEO spawns agents via:
factory agent <role> --task "<task description>" --project /path
```

| Role | Prompt File | Purpose | Key Output |
|------|------------|---------|------------|
| **CEO** | `ceo.md` (47KB) | Orchestrate full lifecycle, make keep/revert decisions | Verdicts, checkpoints |
| **Researcher** | `researcher.md` | Domain research, project introspection, web search | `.factory/strategy/research.md` |
| **Strategist** | `strategist.md` | Generate prioritized hypotheses using FEEC framework | `.factory/strategy/current.md` |
| **Builder** | `builder.md` | Implement one focused change per GitHub issue | Feature branch + PR |
| **Reviewer** | `reviewer.md` | Guard enforcement, scope check, code quality | PASS/FAIL verdict |
| **Evaluator** | `evaluator.md` | Run evals, score before/after, interpret results | `CompositeScore` JSON |
| **Archivist** | `archivist.md` | Record everything to Obsidian vault or `.factory/archive/` | Vault notes, dashboards |

**Agent constraints:**
- Builder: implements ONLY what the issue asks, cannot modify `eval/score.py` or `.factory/`
- Reviewer: guard violations are non-negotiable — always revert
- Archivist: MANDATORY after every agent — Sacred Rule 7 (`ceo.md:908-918`)
- CEO: max 2 redirects per agent before accepting output

---

### 3. Three-Tier Eval System

**Source:** `factory/eval/runner.py`, `factory/eval/hygiene.py`, `factory/eval/growth.py`, `factory/eval/scorer.py`

#### Tier 1: Hygiene (6 mandatory dimensions)

Always computed automatically from project tooling:

| Dimension | Weight | What It Measures |
|-----------|--------|-----------------|
| `tests` | 0.30 | Test suite pass rate (`pytest -v` or detected) |
| `lint` | 0.15 | Lint error count (`ruff check .` or detected) |
| `type_check` | 0.10 | Type errors (`mypy` or detected) |
| `coverage` | 0.25 | Test coverage percentage (80% threshold) |
| `guard_patterns` | 0.10 | Scope glob matching works correctly |
| `config_parser` | 0.10 | `factory.md` parses without errors |

#### Tier 2: Growth (5 mandatory dimensions)

Computed locally by analyzing codebase and experiment history:

| Dimension | Weight | What It Measures |
|-----------|--------|-----------------|
| `capability_surface` | 0.28 | Modules + public functions + CLI entry points |
| `experiment_diversity` | 0.22 | Variety of hypothesis categories (FEEC) |
| `observability` | 0.20 | Logging, structured logging, request tracing |
| `research_grounding` | 0.16 | Citations per experiment in history |
| `factory_effectiveness` | 0.14 | Keep rate and score trajectory |

#### Tier 3: Project Eval (N user-defined dimensions)

Custom dimensions defined in `factory.md` `## Project Eval`:

```markdown
## Project Eval
- name: benchmark_accuracy
  command: python eval/benchmark.py
  parse: json
  weight: 0.5
  timeout: 300
  description: Run benchmark suite
- name: e2e_smoke
  command: bash tests/smoke.sh
  parse: exit_code
  weight: 0.5
```

**Parse modes:** `json` (output `{"score": 0.0-1.0}`) or `exit_code` (0=pass, non-zero=fail)

#### Weight Distribution

| Scenario | Hygiene | Growth | Project |
|----------|---------|--------|---------|
| No project eval (default) | 50% | 50% | 0% |
| Project eval, no explicit weights | 30% | 20% | 50% |
| Custom `## Eval Weights` | User-specified (auto-normalized to sum=1.0) |

**Composite scoring** (`factory/eval/scorer.py:46`):
```
composite = sum(dimension.score * dimension.normalized_weight for all dimensions)
passed = (composite >= threshold) AND (len(guard_violations) == 0)
```

Guard violations force failure regardless of score.

---

### 4. FEEC Hypothesis Prioritization

**Source:** `factory/strategy.py:32-68`

Hypotheses are classified into 4 priority categories via keyword matching:

| Priority | Category | Keywords | When to Use |
|----------|----------|----------|-------------|
| 1 (highest) | **FIX** | bug, crash, error, fail, regression, broken, repair | Tests failing, crashes observed |
| 2 | **EXPLOIT** | improve, increase, extend, enhance, optimize, boost | Build on recent success |
| 3 | **EXPLORE** | (default catch-all) | Try something new |
| 4 (lowest) | **COMBINE** | combine, merge, integrate, unify, consolidate | Merge successful approaches |

**Stuck detection** (`strategy.py:93-126`): After 3+ consecutive reverts in the same category, the Strategist must pivot to a different category.

**Anti-pattern detection** (`strategy.py:150-176`): Hypotheses >60% similar (Jaccard on word tokens) to previously reverted experiments are flagged.

---

### 5. ACE Self-Improvement System

**Source:** `factory/ace/` — Autonomous Context Engineering

ACE makes agents learn from outcomes. Three-phase loop:

#### Phase 1: Reflect (`factory/ace/reflector.py`, 746 lines)
- Loads experiment histories from all managed projects
- Extracts patterns: which hypothesis categories succeed/fail, which agents struggle
- Generates candidate behavioral bullets for all 7 agent roles
- Example: if bugfix hypotheses have 94% keep rate → generate DO bullet for Strategist

#### Phase 2: Curate (`factory/ace/curator.py`, 150 lines)
- Merges candidates with existing playbook items (similarity threshold: 0.75)
- Prunes net-negative items (harmful - helpful >= 3)
- Deduplicates semantically similar rules
- Caps at 15 items per playbook

#### Phase 3: Inject (`factory/ace/injector.py`, 47 lines)
- Auto-loads playbooks from `factory/agents/playbooks/<role>.md`
- Appends to agent prompts at invocation time (transparent to agents)

**Playbook format** (`factory/ace/models.py:16-48`):
```markdown
---
role: strategist
updated: 2026-04-22
item_count: 2
---

## Behavioral Playbook — Strategist

### DO
- [strat-00001] helpful=5 harmful=0 :: Bugfix hypotheses are reliable (94% keep rate)...

### DON'T
- [strat-00003] helpful=0 harmful=4 :: Avoid combining 3+ approaches in one PR...
```

Each item tracks `helpful` (kept experiments) and `harmful` (reverted experiments) counters. `net_score = helpful - harmful`.

**Run ACE:**
```bash
factory ace /path/to/project --projects-dir ~/all-projects
```

---

### 6. Configuration Reference

**File:** `factory.md` in project root → parsed into `.factory/config.json`

#### Complete Section Reference

| Section | Type | Required | Default | Pydantic Field |
|---------|------|----------|---------|----------------|
| `## Goal` | `str` | Yes | — | `config.goal` |
| `## Scope / ### Modifiable` | `list[str]` (globs) | Yes | — | `config.scope` |
| `## Scope / ### Read-only` | `list[str]` | No | `[]` | (advisory only) |
| `## Guards` | `list[str]` | Yes | — | `config.guards` |
| `## Eval / ### Command` | `str` (in code block) | Yes | — | `config.eval_command` |
| `## Eval / ### Threshold` | `float` | Yes | — | `config.eval_threshold` |
| `## Target Branch` | `str` | No | `"main"` | `config.target_branch` |
| `## Project Eval` | `list[ProjectEvalDimension]` | No | `[]` | `config.project_eval` |
| `## Eval Weights` | `EvalWeights` | No | auto | `config.eval_weights` |
| `## Hypothesis Budget` | `HypothesisBudget` | No | `{min_growth:2, min_fix:0, max_total:7}` | `config.hypothesis_budget` |
| `## Smoke Test` | `str` (in code block) | No | `""` | `config.smoke_test` |
| `## Constraints` | `list[str]` | No | `[]` | `config.constraints` |

#### Minimal Example

```markdown
## Goal
Build a production-quality Python CLI tool.

## Scope
### Modifiable
- src/**/*.py
- tests/**/*.py

## Guards
- Do not delete existing tests

## Eval
### Command
```bash
python eval/score.py
```

### Threshold
0.8
```

#### Advanced Example (ML project with benchmarks)

```markdown
## Goal
Improve inference latency and accuracy of the recommendation engine.

## Scope
### Modifiable
- src/**/*.py
- ml/**/*.py
- tests/**/*.py

### Read-only
- README.md
- .github/workflows/**

## Guards
- Do not modify the training pipeline
- Do not introduce breaking changes to the serving API

## Eval
### Command
```bash
python eval/score.py
```

### Threshold
0.78

## Target Branch
develop

## Project Eval
- name: inference_latency
  command: python eval/benchmark_latency.py
  parse: json
  weight: 0.4
  timeout: 600
  description: Latency benchmark suite
- name: accuracy_score
  command: python eval/benchmark_accuracy.py
  parse: json
  weight: 0.4
  timeout: 600
  description: Accuracy on validation set
- name: training_stability
  command: python eval/check_training.py
  parse: exit_code
  weight: 0.2
  timeout: 300

## Eval Weights
- hygiene: 0.25
- growth: 0.25
- project: 0.50

## Hypothesis Budget
- min_growth: 3
- min_fix: 1
- max_total: 10

## Smoke Test
```bash
python -c "from ml.serving import load_model; assert load_model('latest')"
```

## Constraints
- Prefer algorithm improvements over hyperparameter tweaks
- Avoid adding new dependencies
```

---

### 7. CEO Orchestration Workflow

**Source:** `factory/agents/prompts/ceo.md` (47KB, ~1070 lines)

#### Improve Mode (core loop) — Step by Step

```
Step 0: OBSERVE
├── 0a. Local study: factory study /path
├── 0b. Researcher agent → .factory/strategy/research.md
├── 0b-review: CEO reviews researcher output (max 2 redirects)
├── 0c. MANDATORY Archivist → record research findings
└── 0d. ACE evolution (meta mode only)

Step 1: HYPOTHESIZE
├── 1a. Strategist agent → prioritized hypotheses
├── 1b. CEO HARD GATE — verify growth dimension, FEEC priority, focus alignment
├── 1c. Write "PLAN APPROVED" or REDIRECT
└── 1d. MANDATORY Archivist → record strategy

Step 2: EXECUTE (per approved hypothesis)
├── 2a. Evaluator → baseline score (score_before)
├── 2b. factory begin → experiment ID
├── 2c. Create GitHub issue
├── 2d. Builder agent → implement on feature branch, open PR
├── 2d-review: CEO reads PR diff BEFORE spawning Reviewer
├── 2d-archive: MANDATORY Archivist
├── 2e. Reviewer agent → guard check, code quality
├── 2e-review: CEO validates Reviewer verdict
├── 2f. Evaluator → post-change score (score_after)
├── 2g. HARD PRECHECK GATE (NON-OVERRIDABLE):
│   ├── score_direction: no regression + meets threshold
│   ├── scope: guard check passes
│   ├── anti_pattern: <60% similar to reverted experiments
│   └── smoke_test: if configured, must pass
├── IF PASS: merge PR, factory finalize --verdict keep
├── IF FAIL: close PR, factory finalize --verdict revert
└── 2h. MANDATORY Archivist → record outcome

Step 3: FINAL ARCHIVE (blocking)
├── Verify all archivist checkpoints exist
└── Final archivist with cycle summary

Step 4: NOTIFY
└── factory notify /path

Step 5: COMMIT FACTORY STATE
└── git add .factory/ && git commit
```

#### Sacred Rules (inviolable, `ceo.md:908-918`)

1. Do not delete or overwrite existing tests
2. Do not modify files outside declared scope
3. Do not introduce secrets or credentials
4. Do not lower the eval threshold
5. Do not skip the eval step
6. Do not merge without guard check passing
7. Do not skip archival checkpoints

---

## Practical Guide

### Installation

```bash
# From source
cd external_libs/remote-factory
uv sync

# Register CEO as Claude Code agent
factory install
```

**Prerequisites:** Python 3.11+, Claude Code (authenticated), Node.js 18+, `uv`, `tmux` (optional)

### Quick Start — Improve an Existing Project

```bash
# 1. Point factory at your project
factory ceo ~/my-project

# Auto-detects state:
#   no .factory/ → runs discover mode first
#   has .factory/ → runs improve mode

# 2. Or be explicit about mode
factory ceo ~/my-project --mode improve
factory ceo ~/my-project --mode meta    # improve + evolve agent playbooks

# 3. Focus on a specific area
factory ceo ~/my-project --focus "auth middleware"

# 4. Continuous improvement (heartbeat loop)
factory run ~/my-project --loop --interval 1800  # every 30 min
factory tmux ~/my-project --loop                  # detached tmux session
```

### Quick Start — Build a New Project from Prompt

```bash
# Build from a text description
factory ceo --prompt "Build a CLI tool that converts CSV to JSON with streaming support"

# Build from an Obsidian vault idea note
factory ceo "weather dashboard"  # fuzzy-matches vault note title
```

### Common CLI Commands

```bash
# State & Discovery
factory detect ~/my-project            # Print current project state
factory discover ~/my-project          # Introspect + generate eval profile

# Initialization
factory init ~/my-project              # Create .factory/ from factory.md
factory init ~/my-project --reparse    # Re-read factory.md, regenerate config

# Evaluation
factory eval ~/my-project                         # Run full 3-tier eval
factory eval ~/my-project --skip-project-eval      # Hygiene + growth only
factory guard ~/my-project --baseline <sha>         # Check guard rules
factory precheck ~/my-project --score-before 0.7 --score-after 0.85

# Experiments
factory begin ~/my-project --hypothesis "Add structured logging"
factory finalize ~/my-project --id 3 --verdict keep
factory history ~/my-project                        # Print experiment table
factory diff ~/my-project --exp1 2 --exp2 3          # Compare experiments
factory explain ~/my-project --exp 3                 # FEEC analysis

# Analysis & Learning
factory study ~/my-project             # Code analysis + observations
factory insights ~/my-project          # Cross-project patterns
factory ace ~/my-project               # Evolve agent playbooks

# Agent Invocation
factory agent researcher --task "..." --project /path
factory agent strategist --task "..." --project /path

# Operations
factory checkpoint ~/my-project        # Save CEO state (crash recovery)
factory resume ~/my-project            # Resume from checkpoint
factory dashboard                      # Web UI on :8420 (SSE real-time)

# Obsidian
factory vault-init                     # Initialize Obsidian vault structure
```

### Important: Use `uv run`

All CLI commands must use `uv run python -m factory` (not bare `factory`) because dependencies are managed via uv:

```bash
uv run python -m factory ceo ~/my-project
uv run python -m factory eval ~/my-project
```

### Writing Your Eval Script

The eval command must output JSON to stdout:

```python
# eval/score.py
import json
import subprocess
import sys

def eval_tests():
    result = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
    passed = result.returncode == 0
    return {
        "name": "tests",
        "score": 1.0 if passed else 0.0,
        "weight": 0.5,
        "passed": passed,
        "details": result.stdout[:500],
    }

def eval_lint():
    result = subprocess.run(["ruff", "check", "."], capture_output=True, text=True)
    errors = result.stdout.count("Found")
    score = max(0.0, 1.0 - errors * 0.1)
    return {
        "name": "lint",
        "score": score,
        "weight": 0.3,
        "passed": score >= 0.8,
        "details": result.stdout[:500],
    }

EVALS = [eval_tests, eval_lint]

if __name__ == "__main__":
    results = [fn() for fn in EVALS]
    json.dump({"results": results}, sys.stdout)
```

### Customizing Agent Behavior Per-Project

Three methods:

1. **Prompt overrides:** Create `.factory/agents/<role>.md` — takes full precedence over factory default
2. **Playbook injection:** Edit `factory/agents/playbooks/<role>.md` — auto-injected into prompts
3. **Configuration:** Tune `factory.md` sections (hypothesis budget, eval weights, guards, constraints)

---

## Gotchas & Pitfalls

1. **Archivist is mandatory, not optional.** Sacred Rule 7 requires spawning Archivist after EVERY agent phase. Skipping it is a violation. The CEO prompt enforces this via checkpoint files (`.factory/reviews/archivist-checkpoints.md`).

2. **Precheck gate is non-overridable.** If `factory precheck` returns `"passed": false`, the change MUST be reverted. CEO cannot override this. Covers: score regression, scope violations, anti-pattern similarity >60%, smoke test failure.

3. **Strategy review is a hard gate.** Builder MUST NOT start until CEO explicitly approves the strategy with "PLAN APPROVED". At least one hypothesis must target a growth dimension.

4. **Eval weights auto-shift when you add Project Eval.** Without explicit `## Eval Weights`, adding `## Project Eval` dimensions changes weights from 50/50/0 to 30/20/50. This can be surprising.

5. **Guard violations override scores.** Even a 0.95 composite score fails if any guard is violated. Guards are binary gates, not weighted.

6. **`factory.md` commands must be in code fences.** The parser extracts the first non-empty line from triple-backtick blocks. Without fences, commands are treated as plain text.

7. **Scope patterns: `src/**` vs `src/**/*.py`.** The first matches everything under `src/` (including non-Python files). The second matches only `.py` files. Be specific.

8. **No remote execution.** Despite the name "remote-factory", all operations run locally. No SSH/cloud provider integration exists.

9. **Growth dimensions are required in every cycle.** If the Strategist generates only hygiene hypotheses (tests, lint, coverage, cleanup), the CEO must redirect. Growth means: capability_surface, experiment_diversity, observability, research_grounding, factory_effectiveness.

10. **Tests passing != project works.** The CEO prompt explicitly requires E2E verification before mode transitions. For UI changes, Playwright screenshots are mandated.

---

## Architecture & Data Flow

### .factory/ Directory Structure

```
.factory/
├── config.json              # Parsed FactoryConfig (from factory.md)
├── eval_profile.json        # Auto-discovered eval dimensions
├── results.tsv              # Append-only experiment history
├── checkpoint.json          # CEO state for crash recovery
├── last_eval.json           # Latest CompositeScore (dashboard feed)
├── events.jsonl             # Append-only structured events
├── experiments/
│   └── 001/
│       ├── hypothesis.md
│       ├── eval_before.json
│       ├── eval_after.json
│       ├── changes.diff
│       └── verdict.json
├── strategy/
│   ├── current.md           # Strategist output
│   ├── observations.md      # Study output
│   ├── research.md          # Researcher output
│   └── insights.md          # Cross-project analysis
├── reviews/
│   ├── <role>-latest.md     # Agent stdout capture
│   ├── ceo-verdict-<role>.md # CEO review verdicts
│   └── archivist-checkpoints.md
└── agents/
    └── <role>.md            # Per-project prompt overrides
```

### Key Pydantic Models (`factory/models.py`)

All models use `ConfigDict(strict=True, extra="forbid")`.

| Model | Lines | Purpose |
|-------|-------|---------|
| `ProjectState` | 15-22 | 5-state enum |
| `HypothesisBudget` | 28-35 | Growth/fix/total slots |
| `ProjectEvalDimension` | 38-48 | Custom eval dimension spec |
| `EvalWeights` | 51-58 | Tier weight distribution |
| `FactoryConfig` | 61-77 | Complete project config |
| `EvalResult` | 82-91 | Single dimension score |
| `CompositeScore` | 94-102 | Aggregated eval result |
| `EvalDimension` | 108-119 | Eval dimension definition |
| `EvalProfile` | 122-131 | Discovered eval profile |
| `ExperimentRecord` | 178-196 | Experiment outcome record |
| `CrossProjectInsights` | 201-250 | Cross-project analysis |
| `Notifier` (Protocol) | 271-279 | Async notification interface |

### Environment Variables

| Variable | Purpose | Required |
|----------|---------|----------|
| `FACTORY_VAULT_PATH` | Obsidian vault path for archival | No (falls back to `.factory/archive/`) |
| `FACTORY_PROJECTS_DIR` | Root dir containing managed projects | No |
| `OBSIDIAN_VAULT_PATH` | Fallback vault path | No |

---

## Sources

All findings derived from direct codebase exploration of:

1. `external_libs/remote-factory/factory/cli.py` (1982 lines) — CLI entry points and subcommands
2. `external_libs/remote-factory/factory/models.py` (279 lines) — All Pydantic v2 models
3. `external_libs/remote-factory/factory/state.py` (88 lines) — Project state detection
4. `external_libs/remote-factory/factory/store.py` (395 lines) — Experiment store and config parsing
5. `external_libs/remote-factory/factory/strategy.py` (176 lines) — FEEC priority heuristic
6. `external_libs/remote-factory/factory/agents/runner.py` (183 lines) — Agent invocation and prompt resolution
7. `external_libs/remote-factory/factory/agents/prompts/ceo.md` (~1070 lines) — CEO orchestration prompt
8. `external_libs/remote-factory/factory/agents/prompts/researcher.md` (118 lines)
9. `external_libs/remote-factory/factory/agents/prompts/strategist.md` (243 lines)
10. `external_libs/remote-factory/factory/agents/prompts/builder.md` (71 lines)
11. `external_libs/remote-factory/factory/agents/prompts/reviewer.md` (87 lines)
12. `external_libs/remote-factory/factory/agents/prompts/evaluator.md` (48 lines)
13. `external_libs/remote-factory/factory/agents/prompts/archivist.md` (210 lines)
14. `external_libs/remote-factory/factory/eval/runner.py` (285 lines) — Eval execution and weight normalization
15. `external_libs/remote-factory/factory/eval/hygiene.py` (538 lines) — 6 hygiene dimensions
16. `external_libs/remote-factory/factory/eval/growth.py` (399 lines) — 5 growth dimensions
17. `external_libs/remote-factory/factory/eval/guards.py` (162 lines) — Guard rule checking
18. `external_libs/remote-factory/factory/eval/scorer.py` (46 lines) — Composite score computation
19. `external_libs/remote-factory/factory/ace/models.py` (126 lines) — PlaybookItem, Playbook
20. `external_libs/remote-factory/factory/ace/reflector.py` (746 lines) — Pattern extraction
21. `external_libs/remote-factory/factory/ace/curator.py` (150 lines) — Playbook pruning
22. `external_libs/remote-factory/factory/ace/injector.py` (47 lines) — Playbook injection
23. `external_libs/remote-factory/factory/discovery/introspect.py` (305 lines) — Language/framework detection
24. `external_libs/remote-factory/factory/discovery/profile.py` (149 lines) — Eval profile building
25. `external_libs/remote-factory/factory/discovery/generate.py` (208 lines) — Eval script generation
26. `external_libs/remote-factory/templates/factory_config.md` (94 lines) — Configuration template
27. `external_libs/remote-factory/CLAUDE.md` (120 lines) — Developer guidance
28. `external_libs/remote-factory/SKILL.md` (62 lines) — CEO skill definition
29. `external_libs/remote-factory/docs/` — Setup, architecture, eval, configuration, ACE, contributing guides
30. `external_libs/remote-factory/tests/` — 878 tests covering all modules
