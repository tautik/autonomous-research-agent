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

![Autonomous Research Agent — High-Level Design](docs/hld.png)

*High-level design: a task flows through a warm start from persistent memory, a feasibility/legitimacy gate,
the tool-using harness loop, an independent referee, and a reflect step that feeds learnings back into
memory. (Source: `docs/hld.excalidraw`, regenerate the PNG with `docs/build_hld.py`.)*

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

## How each piece works (walking the diagram)

**The math/methods used (the notes on the arrows).** Before the components: the concrete techniques the agent
applies on real benchmarks — *grouped Spearman* and *rank-average consensus* (ProteinGym), *convex-hull / F1
stability scoring* (MatBench), the *weighted-mean ceiling* (the feasibility arithmetic), and *held-out
validation with margin > baseline-reproduction error* (the anti-leakage, anti-noise discipline). These are the
scoring + verification primitives the boxes below plug into.

**1. User task** — The only input: a plain-language description of a benchmark or research problem (+ optional
links), passed via `--task` / `--task-file`. There's no per-task config or schema — the agent works out the
scoring, the data source, and the method itself. Deliberately low-ceremony: a new benchmark is just a paragraph.

**2. Warm start — CoALA memory preamble** (`core/reflect.py::memory_preamble`) — Before the loop runs, the
agent recalls what prior runs learned. It assembles the relevant episodic history + distilled semantic facts +
verified skills into a preamble prepended to the goal. Each run therefore starts *warm* — it doesn't
re-derive (or re-break) things it already figured out on earlier runs of the same task.

**3. CoALA 3-layer memory** (`core/experience.py`, `knowledge.py`, `skills.py`) — Persistent memory across
runs, in three layers (the CoALA model): **episodic** = raw run history (`experience.py`); **semantic** =
distilled current truths — verified facts, constants, what-beats-what (`knowledge.py`); **procedural/skills**
= reusable, verified capabilities retrieved by description (`skills.py`). All stored as JSONL. It's written by
Reflect and read by Warm start — the feedback loop that lets the agent get better across runs.

**4. Feasibility gate + Legitimacy linter** (`core/feasibility.py`, `legitimacy.py`) — The pre-spend guard,
run at round 0 for ~$0. *Feasibility* decomposes a composite metric into weighted components, estimates the
reachable ceiling from each component's honest best value, and classifies the task **"inference-method board"**
(winnable) vs **"model-quality wall"** (stop). *Legitimacy* tags every metric `first_party / published / proxy`
and refuses mixed provenance, reuse of others' published outputs, or a tuned knob that also moves the labels
(leakage). This is what stops the agent chasing an impossible or illegitimate win before burning compute.

**5. Certify honest negative** — If the gate finds the target is a frozen model-quality wall (or the only path
is illegitimate), the correct output is a *certified honest negative*: the validated pipeline + the quantified
ceiling + the binding-lever diagnosis. This is a **valid terminal success**, not a failed run — the agent
reports "can't beat X, and here's exactly why" instead of manufacturing a number.

**6. Harness loop** (`core/harness.py`) — The core agent loop: the model proposes a tool call, the harness
executes it, feeds back the observation, and repeats until `finish` / budget / max-steps. It's a plain,
auditable ReAct-style loop that writes a full transcript. Its tools:
- **web_search / fetch_url** — learn the domain, find the official scorer, read the leaderboard/data docs.
- **detached GPU jobs** (`core/cua_detached.py`, `images.py`) — fire-and-forget Modal GPU jobs that write a
  *checked completion signal* to a volume, so they survive client disconnect; pre-staged images avoid per-job
  install. Polling waits ~2 min per call, so a multi-hour job costs a handful of steps, not hundreds.
- **evolutionary search** (`core/worker.py`) — an OpenEvolve-based search that mutates and improves a candidate
  solution program against the task's evaluator (the optional `search` extra).

**7. finish** — The agent's claim: the best measured result, *how* it was measured, the baseline it reproduced,
and the honest caveats. It is **not** accepted directly — it must pass the referee.

**8. Independent Referee** (`core/referee.py`) — Maker ≠ checker for the *result*. A **different-family** model
audits the finish claim against a strict checklist: exact baseline reproduction, margin bigger than the
scorer's own reproduction error, no leakage/training, all constraints obeyed, and measured-not-guessed. It can
**VETO** — bouncing the agent back with specific objections to fix (bounded retries) — or **approve**.
Fail-open, so it never wedges a run. It's the last line of defence against a plausible-but-wrong "win."

**9. Reflect — record run** (`core/reflect.py::record_run`) — After an approved finish (or an honest negative),
the run is recorded to episodic memory and distilled into semantic facts + any new verified skills. This closes
the **learning loop**: what this run discovered becomes what the next run starts warm with.

**Guards** (`core/loop_guard.py`, `spend.py`) — Cross-cutting safety wrapped around the loop: the loop-guard
blocks identical repeated tool calls (except legitimate polling), spend-tracking halts at the USD budget, and
the model call has retry/backoff. Together they stop the loop thrashing, overspending, or dying on a transient
API error.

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
