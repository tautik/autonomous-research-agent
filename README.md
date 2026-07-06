# Autonomous Research Agent

Hand it a benchmark or research problem **in plain language**, and it runs the whole loop by itself:
works out how the task is scored, gets the data, builds and analyses a solution, **verifies its own numbers
against known references**, and reports an **honest** result — including, crucially, when the honest result
is *"this isn't a real win."*

The design goal isn't "get a big number." It's **a system you can trust**: it reproduces baselines before
believing its own scorer, refuses to fit to eval labels, checks whether a target is even reachable *before*
spending compute, and has an independent referee veto any final claim it can't back up.

> Results this agent produced (honest, reproducible) live in a separate repo:
> **[benchmark-auto-agent](https://github.com/tautik/benchmark-auto-agent)** — e.g. it *equalised* the #1
> on ProteinGym DMS-Indels, and *proved* the MatBench Discovery #1 isn't beatable inference-only.

---

## Architecture

```mermaid
flowchart TD
    U["Task in plain language<br/>(+ optional links)"] --> WS

    subgraph MEM["CoALA memory (persists across runs)"]
        EP["episodic<br/>experience.py"]
        SEM["semantic<br/>knowledge.py"]
        PROC["procedural / skills<br/>skills.py"]
    end

    WS["Warm start: memory_preamble<br/>reflect.py"] --> GATE
    MEM -. recall .-> WS

    GATE{"Feasibility gate<br/>feasibility.py<br/>+ legitimacy linter<br/>legitimacy.py"} -->|"reachable & legal"| LOOP
    GATE -->|"model-quality wall /<br/>illegitimate"| NEG["Certify honest negative<br/>(a valid outcome)"]

    subgraph LOOP["Harness loop — harness.py (model proposes tool calls)"]
        direction LR
        T1["web_search / fetch_url"]
        T2["run_on_cua_detached + poll<br/>detached Modal GPU jobs<br/>cua_detached.py · images.py"]
        T3["run_evolution<br/>evolutionary search · worker.py"]
    end

    LOOP --> FIN["finish (best measured result,<br/>baseline, honest caveats)"]
    FIN --> REF{"Independent REFEREE<br/>referee.py<br/>(different-family model,<br/>maker ≠ checker)"}
    REF -->|"veto: fix these objections"| LOOP
    REF -->|"approved"| REC["Record run → reflect.py<br/>updates episodic + semantic + skills"]
    NEG --> REC
    REC -. learns .-> MEM

    G1["Guards: loop_guard.py (repeat-block),<br/>spend.py (budget), retry/backoff"] -.-> LOOP
```

### Components

| Module | Role |
|---|---|
| `run_agent.py` | Entry point / CLI. Assembles tools, wraps `finish` with the referee gate, warm-starts from memory. |
| `core/harness.py` | The agent loop: model proposes tool calls → execute → observe → repeat until `finish`/budget/steps. |
| `core/feasibility.py` | **Pre-spend gate.** Decomposes a composite metric, computes the reachable ceiling, and classifies the task *"model-quality wall"* (stop) vs *"inference-method board"* (winnable) — before burning compute. |
| `core/legitimacy.py` | **Provenance linter.** Tags every metric `first_party / published / proxy`; refuses to mix provenances, stitch a headline from others' published outputs, or let a tuned knob touch the labels (leakage). |
| `core/referee.py` | **Independent auditor** (a *different-family* model) that vetoes any final claim lacking exact baseline reproduction, a margin bigger than the scorer error, or clean provenance. Maker ≠ checker. |
| `core/reflect.py` · `experience.py` · `knowledge.py` · `skills.py` | **CoALA 3-layer memory** — episodic (raw runs), semantic (distilled truths), procedural (reusable verified skills). Warm-starts each run; records + distills after. |
| `core/cua_detached.py` · `images.py` | **Detached Modal GPU compute** — fire-and-forget jobs that survive client disconnect (checked completion signal on a volume), pre-staged images to avoid per-job install. |
| `core/worker.py` | Evolutionary-search stage (OpenEvolve) for solution refinement. |
| `core/stop.py` · `loop_guard.py` · `spend.py` | Stopping verifier, repeat-call guard, budget accounting. |
| `tasks/` | Example task adapters (`proteingym_indels`, `matbench_discovery`) showing the preprocess → signal → score contract. |

---

## The honesty contract (why this is different)

1. **Reproduce the baseline first, exactly.** A scorer that can't reproduce a known published number is
   wrong; a "win" whose margin is smaller than that reproduction error is noise.
2. **No leakage.** Never tune weights/thresholds against evaluation labels; validate on held-out data.
3. **Provenance.** A result is legitimate only if *we ran it* first-party, one consistent method.
4. **Feasibility before spend.** If the binding term is a frozen model-quality property, report the honest
   negative instead of burning GPU.
5. **An earned "we can't beat this" is a valid, valuable result.**

---

## Quickstart

```bash
# 1. install (uv recommended)
uv sync                    # or: pip install -e .
uv sync --extra search     # optional: adds OpenEvolve for the evolutionary-search stage

# 2. credentials (never commit these)
cp .env.example .env       # then fill in:
#   OPENROUTER_API_KEY=...  (LLM brain, OpenAI-compatible endpoint)
#   MODAL_TOKEN_ID / MODAL_TOKEN_SECRET  (optional: detached GPU compute)

# 3. run the agent on a task
python run_agent.py --task "Beat the #1 on <benchmark>: <plain-language description + links>" \
    --model openai/gpt-5-mini --budget 5 --max-steps 40
# or: --task-file mytask.md
```

Key flags: `--task` / `--task-file`, `--model` (any OpenRouter model id), `--budget` (USD), `--max-steps`,
`--task-id` (stable key for cross-run memory).

---

## Tests

```bash
# offline framework tests — no keys, no data, no optional deps:
for t in test_feasibility test_referee test_detached test_skills test_stop test_discovery test_allowlist test_lint; do
  python tests/$t.py; done
```
These 8 verify the load-bearing logic (feasibility gate, legitimacy/referee, memory/skills, detached-job
routing, stop, lint). The remaining `tests/` are **integration tests** that need benchmark data, API keys,
or the `search` extra.

---

## Repository layout

```
run_agent.py        entry point / CLI
PROMPT.md           the reference methodology the agent follows
core/               the framework (harness, memory, referee, feasibility, legitimacy, compute, guards)
tasks/              example task adapters (illustrative; benchmark data not bundled)
tests/              offline framework tests + integration tests
```

Data, run logs, credentials, and the vendored search engine are intentionally **not** included (see
`.gitignore`). Bring your own benchmark data + keys.
