"""Agent-driven SIGNAL EXPLORATION (the capability the builder was doing by hand).

A capable agent (gpt-5-mini) is given research tools (web_search, fetch_url) AND an empirical tester
(test_signal: write a feature, get the honest bar verdict). It explores the indel-signal space itself
— researches methods, writes + tests features, discovers dead ends — and reports COVERAGE + its
conclusion about the lever. Budget + steps are runtime args. Run:
  set -a; source .env; set +a
  uv run python -m tasks.proteingym_indels.explore --budget 2.0 --max-steps 12
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from core.cua import CUA
from core.harness import Agent
from core.ledger import Ledger
from core.provisioned import fetch_url, web_search
from core.tools import Tool, fs_tools

MAX_CUA_CALLS = 3   # deterministic GPU-cost bound (like the worker iteration cap)

GOAL = """You are a research agent. Goal: find the LEVER that improves INDEL (insertion/deletion)
protein-mutation fitness scoring on ProteinGym DMS-Indels, beyond a frozen ProGen2 ensemble baseline
(~0.49 tune; the record, PoET, is 0.517). Naive hand features (profile conservation, gap-frequency)
add <0.005 and are noise-dominated — so do NOT just keep guessing features. Work like a researcher.

DO IT IN THIS ORDER:

STEP 1 — RESEARCH FIRST (before writing ANY feature). Use web_search + fetch_url to find out HOW the
TOP methods on ProteinGym DMS-Indels actually score indels, and WHY they beat single-sequence models
like ProGen2. Search things like the ProteinGym indel leaderboard and the top methods. For each method
you learn about, record_coverage(method, 'researched', note=how it scores indels + is it MSA-based /
single-seq / coupling-based / a model you'd need to run). Spend several steps here. Identify what the
single source of the gap between ProGen2 (~0.46) and the best (~0.52) actually is.

STEP 2 — TEST (at most ~3 features; test_signal is SLOW, so be selective). Only test ideas your
research suggests could work as a pure python feature. Write a file defining
    def feature(assay, api): -> 1D numpy array, one score per mutant (higher = fitter)
then test_signal(path). It returns the honest verdict (tune_lift, inner_lift, inner_noise, per-category,
passed). api (NO sealed, NO network): api.baseline(assay), api.mutants(assay), api.profile(assay)
{wt, logfreq[L,20], log_odds[L,20], gap_freq[L], cons[L], col_of, L}, api.align(wt,mut)->(matched,
deleted, n_inserted)|None, api.AA_IDX.

STEP 3 — IF the lever is a heavyweight model (e.g. an MSA-CONDITIONED language model), you have a GPU
escape hatch: run_on_cua(commands, pip, gpu) provisions a Modal GPU dev environment where you CAN
pip-install, clone repos, download public weights, and run a GPU job (cost-bounded to a few calls).
Use it to actually TRY the discovered method if feasible. If it's too heavy even for that, NAME the
lever explicitly via record_coverage — naming it is itself a valuable finding, not a failure.

finish with: the methods you covered, the best buildable result, and your conclusion naming the lever
and whether it is reachable here."""


def run_explore(run_dir, model="openai/gpt-5-mini", budget=2.5, max_steps=12, fresh=True):
    """Run the agent-driven signal exploration. Returns {coverage, cost, summary}. Callable by the
    planner (via the task interface) as an EXPLORE phase, or standalone via main()."""
    if fresh and os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    agent = Agent(workspace=os.path.join(run_dir, "workspace"),
                  transcript_path=os.path.join(run_dir, "transcript.jsonl"), model=model)
    sb = agent.sandbox
    ledger = Ledger(os.path.join(run_dir, "coverage_ledger.jsonl"))
    coverage = []

    def _web_search(query, max_results=6):
        return json.dumps(web_search(query, max_results=max_results))[:3000]

    def _fetch_url(url):
        return json.dumps(fetch_url(url))[:6500]

    def _test_signal(feature_path):
        try:
            full = sb.safe(feature_path)
        except Exception as e:
            return f"bad path: {e}"
        try:
            out = subprocess.run([sys.executable, "-m", "tasks.proteingym_indels.signal", full],
                                 cwd=ROOT, capture_output=True, text=True, timeout=1200)
            v = json.loads(out.stdout.strip().splitlines()[-1])
        except Exception as e:
            return json.dumps({"error": f"{e}", "stderr": (out.stderr[-300:] if "out" in dir() else "")})
        return json.dumps(v)

    cua_calls = {"n": 0}

    def _run_on_cua(commands, pip="", gpu="H100"):
        """Provision a Modal GPU dev environment, run shell commands, return output. GPU-cost-bounded."""
        if cua_calls["n"] >= MAX_CUA_CALLS:
            return f"CUA call cap reached ({MAX_CUA_CALLS}) — deterministic GPU-cost bound."
        cua_calls["n"] += 1
        pips = [p for p in pip.split() if p]
        try:
            with CUA(gpu=gpu, pip=pips, timeout=1800) as c:
                out = [c.run("sh", "-c", cmd.strip()) for cmd in commands.split("\n") if cmd.strip()]
            return json.dumps(out)[:3500]
        except Exception as e:
            return f"CUA error: {e}"

    def _record_coverage(area, verdict, note=""):
        coverage.append({"area": area, "verdict": verdict, "note": note})
        ledger.add(f"signal area: {area}", "MEASURED" if "fail" in verdict.lower() or "+" in verdict
                   else "PREDICTED", value=verdict, note=note)
        return f"recorded coverage: {area} -> {verdict}"

    tools = fs_tools(sb) + [
        Tool("web_search", "Search the web; returns titles+urls.",
             {"type": "object", "properties": {"query": {"type": "string"},
              "max_results": {"type": "integer"}}, "required": ["query"]}, _web_search),
        Tool("fetch_url", "Fetch a web page and return its text.",
             {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}, _fetch_url),
        Tool("test_signal", "Measure a per-mutant feature you wrote (file defining feature(assay,api)) "
             "against the honest bar. Returns tune/inner lift, noise, per-category, passed.",
             {"type": "object", "properties": {"feature_path": {"type": "string"}},
              "required": ["feature_path"]}, _test_signal),
        Tool("run_on_cua", "Provision a Modal GPU dev environment (CUA) and run shell commands in it: "
             "pip-install deps, clone repos, download weights from public sources, run a GPU job. Use "
             "this to actually TRY a heavyweight discovered method (e.g. a model). GPU-cost-bounded "
             f"(max {MAX_CUA_CALLS} calls). pip: space-separated packages; commands: newline-separated shell.",
             {"type": "object", "properties": {"commands": {"type": "string"}, "pip": {"type": "string"},
              "gpu": {"type": "string"}}, "required": ["commands"]}, _run_on_cua),
        Tool("record_coverage", "Log an approach you covered and its verdict.",
             {"type": "object", "properties": {"area": {"type": "string"}, "verdict": {"type": "string"},
              "note": {"type": "string"}}, "required": ["area", "verdict"]}, _record_coverage),
        Tool("finish", "Finish with coverage list, best result, and the lever conclusion.",
             {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
             lambda summary="": f"DONE: {summary}"),
    ]

    # forcing function: stop the agent rabbit-holing in research; push it to ACT then conclude
    nudges = {"n": 0}

    def step_hook(step, counts):
        research = counts.get("web_search", 0) + counts.get("fetch_url", 0)
        recorded = counts.get("record_coverage", 0)
        cua = counts.get("run_on_cua", 0)
        # phase 1: stop rabbit-holing in research -> record findings
        if research >= 6 and recorded == 0 and cua == 0 and nudges["n"] < 3:
            nudges["n"] += 1
            return ("You have researched enough — STOP calling web_search/fetch_url. record_coverage "
                    "naming the methods you found and THE LEVER.")
        # phase 2: once findings are recorded, REQUIRE actually trying the lever on CUA before finishing
        if recorded >= 1 and cua == 0 and nudges["n"] < 5:
            nudges["n"] += 1
            return ("Before you finish you MUST actually TRY the lever, not just describe it. Call "
                    "run_on_cua now to provision a GPU env and attempt to set up + run the discovered "
                    "method (e.g. pip-install its deps, clone its repo, download public weights, run a "
                    "minimal scoring). Report how far you get. Only call finish AFTER a run_on_cua attempt.")
        return None

    print(f"[explore] model={model} budget=${budget} max_steps={max_steps}")
    out = agent.run(GOAL, tools=tools, max_steps=max_steps, budget_cap=budget, step_hook=step_hook)
    for c in coverage:
        print(f"  [{c['verdict']}] {c['area']}  {('- ' + c['note']) if c['note'] else ''}")
    json.dump({"coverage": coverage, "cost": out["cost"]}, open(os.path.join(run_dir, "coverage.json"), "w"), indent=2)
    return {"coverage": coverage, "cost": out["cost"], "transcript": out["transcript"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--model", default=os.environ.get("AGENT_MODEL", "openai/gpt-5-mini"))
    a = ap.parse_args()
    run_explore(os.path.join(ROOT, "runs", "explore_signal"), model=a.model,
                budget=a.budget, max_steps=a.max_steps)


if __name__ == "__main__":
    main()
