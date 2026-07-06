"""Drive the autonomous research agent on ANY task.

Feed a plain-language task (+ optional links). The agent runs the reference methodology in PROMPT.md
with the full toolset — research (web_search/fetch_url), data (fetch_dataset), build+evolve its own
solution (run_evolution), and GPU compute (run_on_cua) — onboarding the task ITSELF (no glue code).

  set -a; source .env; set +a
  uv run python run_agent.py --task "your task here" --link https://... --budget 3 --max-steps 20
  uv run python run_agent.py --task-file mytask.md
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from core.cua import CUA
from core.cua_detached import poll_detached, start_detached
from core.harness import Agent
from core.provisioned import dataset_status, fetch_url, request_host, start_dataset_fetch, web_search
from core.knowledge import Knowledge
from core.reflect import memory_preamble, record_run
from core.referee import audit as referee_audit
from core.skills import SkillLibrary
from core.tools import Tool, fs_tools
from core.worker import run_worker

MAX_CUA_CALLS = 200      # provisioned-env calls (data onboarding + compute); budget is the real bound.
                         # Higher because heavy-model runs fan out many detached probe/compute jobs.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None)
    ap.add_argument("--task-file", default=None)
    ap.add_argument("--link", action="append", default=[])
    ap.add_argument("--name", default="agent_run")
    ap.add_argument("--task-id", default=None, help="stable key for cross-run memory (defaults to --name)")
    ap.add_argument("--budget", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--worker-max-iters", type=int, default=60)
    ap.add_argument("--model", default=os.environ.get("AGENT_MODEL", "openai/gpt-5-mini"))
    a = ap.parse_args()

    task = open(a.task_file).read() if a.task_file else a.task
    if not task:
        sys.exit("provide --task or --task-file")
    task_id = a.task_id or a.name          # stable key for cross-run memory
    system = open(os.path.join(ROOT, "PROMPT.md")).read()

    run_dir = os.path.join(ROOT, "runs", a.name)
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    ws = os.path.join(run_dir, "workspace")
    agent = Agent(workspace=ws, transcript_path=os.path.join(run_dir, "transcript.jsonl"), model=a.model)
    sb = agent.sandbox
    counters = {"evolve": 0, "cua": 0}

    def _web_search(query, max_results=6):
        return json.dumps(web_search(query, max_results=max_results))[:3000]

    def _fetch_url(url):
        return json.dumps(fetch_url(url))[:6500]

    def _fetch_dataset(url, filename, expected_size=0):
        dest = sb.safe(filename)
        st = start_dataset_fetch(url, dest, expected_size=int(expected_size) or None)
        if st.get("state") == "failed":
            return json.dumps(st)
        t = time.time()
        while time.time() - t < 300:
            s = dataset_status(dest)
            if s.get("state") in ("complete", "failed"):
                return json.dumps(s)
            time.sleep(5)
        return json.dumps(dataset_status(dest))

    def _run_evolution(initial_program, evaluator, iterations=20, budget=1.0):
        counters["evolve"] += 1
        wd = os.path.join(run_dir, f"evolve_{counters['evolve']}")
        r = run_worker(sb.safe(initial_program), sb.safe(evaluator), workdir=wd,
                       iterations=int(iterations), max_iters=a.worker_max_iters, num_islands=2,
                       parallel_evaluations=2, eval_timeout=120, wall_clock_timeout=1200)
        if r.get("best_program") and r.get("best_score") is not None:
            shutil.copy2(r["best_program"], os.path.join(ws, "best_program.py"))
            return f"evolution done: best combined_score={r['best_score']:.6f} (saved best_program.py). status={r['status']}"
        return (f"evolution status={r['status']}, no best program (error={r.get('error')}). Check the "
                "initial program has # EVOLVE-BLOCK-START/END and the evaluator defines "
                "evaluate(path)->{'combined_score': float}.")

    def _run_on_cua(commands, pip="", gpu="none"):
        if counters["cua"] >= MAX_CUA_CALLS:
            return f"CUA cap reached ({MAX_CUA_CALLS})."
        counters["cua"] += 1
        g = None if str(gpu).lower() in ("none", "", "cpu") else gpu   # default CPU (data prep); ask for GPU explicitly
        try:
            with CUA(gpu=g, pip=[p for p in pip.split() if p], timeout=1800) as c:
                # anything written under /cache persists on the cua-cache volume; pull it local with pull_cache.
                # Run the WHOLE block as ONE bash script (not line-by-line) so multi-line python via heredoc
                # (`python - <<'PY' ... PY`), `&&` chains, and here-docs work as written — the agent can put
                # real, debuggable scripts on the box instead of one shell line at a time.
                out = c.run("bash", "-c", commands)
            return json.dumps(out)[:3500]
        except Exception as e:
            return f"CUA error: {e}"

    def _run_on_cua_detached(commands, pip="", gpu="h100", image=""):
        """Spawn a LONG job (heavy inference) that runs DETACHED on a GPU box and SURVIVES disconnects —
        returns a job_id immediately; poll it with poll_cua_job. Use for anything >~15 min. For MLIP /
        materials model work pass image="mlip" (pre-staged torch+CUDA+materials stack — no per-job install,
        no libnvrtc error). Spawning is cost-bounded; polling is free."""
        if counters["cua"] >= MAX_CUA_CALLS:
            return f"CUA cap reached ({MAX_CUA_CALLS})."
        counters["cua"] += 1
        try:
            return json.dumps(start_detached(commands, pip=[p for p in pip.split() if p], gpu=gpu,
                                             image_tag=(image or None)))
        except Exception as e:
            return f"detached spawn error: {e}"

    def _poll_cua_job(job_id, tail=2000, wait_s=120):
        """Check a detached job's CHECKED status (+ log tail). FREE/uncapped. By default WAITS up to
        wait_s (120s) for the job to finish before returning — so a long job costs a handful of poll-steps,
        not hundreds. Set wait_s=0 for an instant snapshot."""
        try:
            return json.dumps(poll_detached(job_id, tail=int(tail), wait_s=int(wait_s)))[:3500]
        except Exception as e:
            return f"poll error: {e}"

    def _pull_cache(volume_path, filename):
        """Copy a file the CUA job wrote to the /cache volume into the LOCAL workspace, so a locally-run
        evaluator/evolution can use data prepared on the provisioned box (closes the data-locality gap)."""
        dest = sb.safe(filename)
        r = subprocess.run(["modal", "volume", "get", "cua-cache", volume_path, dest, "--force"],
                           capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(dest):
            return f"pulled {volume_path} -> {filename} ({os.path.getsize(dest)} bytes)"
        return f"pull failed: {(r.stderr or r.stdout)[-600:]}"

    def _request_host(host, reason=""):
        return json.dumps(request_host(host, reason))

    def _record_result(metric, note=""):
        agent.results.append({"metric": metric, "note": note})
        return f"recorded: {metric}"

    _skills = SkillLibrary()

    def _recall_skills(query):
        """Retrieve verified, reusable skills from the procedural memory — COMPOSE these instead of
        re-deriving. Returns each skill's when-to-use + description + code snippet."""
        hits = _skills.search(query, k=4)
        if not hits:
            return "(no matching skills — proceed, and consider add_skill once you verify a new approach)"
        return "\n\n".join(f"### {s['name']} [{'verified' if s['verified'] else 'unverified'}]\n"
                           f"when: {s.get('when_to_use', '')}\n{s['description']}\ncode:\n{s['code']}" for s in hits)

    def _add_skill(name, description, code, when_to_use=""):
        """Save a NEW reusable skill to procedural memory AFTER you've verified it works — so future runs
        compose it instead of re-deriving."""
        _skills.add(name, description, code, when_to_use=when_to_use, verified=True, evidence="added by agent run")
        return f"skill saved: {name}"

    def _recall_knowledge(task):
        """Load the distilled current-truth KNOWLEDGE-STATE for a task (metric + validated constants,
        components + best values, strong/illegal building blocks, best result, open gaps, ruled-out
        dead-ends) — so you resume from what's known instead of re-deriving. Blank if none exists yet."""
        from core.knowledge import DIR as _KDIR
        out = Knowledge(task).render()
        if "no prior knowledge" in out.lower():
            avail = sorted(os.path.splitext(f)[0] for f in os.listdir(_KDIR)) if os.path.isdir(_KDIR) else []
            if avail:
                out += (f"\n\n(no file for task={task!r}. Available task-knowledge names: "
                        f"{', '.join(avail)} — retry recall_knowledge with an EXACT name.)")
        return out

    # INDEPENDENT REFEREE gate on finish (maker != checker for the RESULT): a different-family model
    # audits the claim; a veto sends the agent back to fix it (bounded), else the run finishes + is recorded.
    _ref = {"vetoes": 0, "recorded": False}

    def _finish(summary=""):
        v = referee_audit(task, summary)      # different-family auditor (Sonnet); fail-open
        agent.results.append({"metric": "referee",
                              "note": ("approved" if v["approved"] else "VETO: " + "; ".join(v.get("objections", [])))
                              + (f" | {v.get('verdict', '')}" if v.get("verdict") else "")})
        if not v["approved"] and _ref["vetoes"] < 2:
            _ref["vetoes"] += 1
            return ("REFEREE_VETO: " + "; ".join(v.get("objections", []) or ["not approved"])
                    + " — address these EXACT objections and call finish again with an honest, corrected result.")
        record_run(task_id, a.name, summary, verdict=v)     # accepted (or veto budget spent) -> learn from it
        _ref["recorded"] = True
        tag = "approved by referee" if v["approved"] else \
            f"FLAGGED by referee after {_ref['vetoes']} vetoes: " + "; ".join(v.get("objections", []))
        return f"DONE ({tag}): {summary}"

    tools = fs_tools(sb) + [
        Tool("web_search", "Search the web; returns titles+urls.",
             {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}},
              "required": ["query"]}, _web_search),
        Tool("fetch_url", "Fetch a web page as text.",
             {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}, _fetch_url),
        Tool("fetch_dataset", "Download a dataset to a workspace file (allow-listed host; verified). "
             "args: url, filename, expected_size(optional).",
             {"type": "object", "properties": {"url": {"type": "string"}, "filename": {"type": "string"},
              "expected_size": {"type": "integer"}}, "required": ["url", "filename"]}, _fetch_dataset),
        Tool("request_host", "Propose a new egress host (auto-approved if public + safe).",
             {"type": "object", "properties": {"host": {"type": "string"}, "reason": {"type": "string"}},
              "required": ["host"]}, _request_host),
        Tool("run_evolution", "Evolve a program (with # EVOLVE-BLOCK markers) scored by an evaluator "
             "(evaluate(path)->{'combined_score':float}). args: initial_program, evaluator, iterations, budget.",
             {"type": "object", "properties": {"initial_program": {"type": "string"}, "evaluator": {"type": "string"},
              "iterations": {"type": "integer"}, "budget": {"type": "number"}},
              "required": ["initial_program", "evaluator"]}, _run_evolution),
        Tool("run_on_cua", f"Provision a Modal box with network + run shell (pip-install a PACKAGE, run its "
             f"data loader, download files, run a model). Defaults to CPU — pass gpu='H100' only for GPU "
             f"work. The `commands` string runs as ONE bash script, so you CAN write multi-line python "
             f"with a heredoc (`python - <<'PY' ... PY`), chain with && , and inspect artifacts inline. "
             f"Files written under /cache PERSIST on the cua-cache volume; pull them local with "
             f"pull_cache. Use this to ONBOARD package-based data AND to run package-based compute (the "
             f"local sandbox is minimal — no sklearn/matbench etc; compute on the box where you pip-installed). "
             f"Cost-bounded ({MAX_CUA_CALLS} calls). args: commands(one bash script), pip(space-sep), gpu(default 'none').",
             {"type": "object", "properties": {"commands": {"type": "string"}, "pip": {"type": "string"},
              "gpu": {"type": "string"}}, "required": ["commands"]}, _run_on_cua),
        Tool("run_on_cua_detached", "Spawn a LONG GPU job (model install + heavy inference, e.g. relaxing "
             "structures or phono3py) that runs DETACHED and SURVIVES disconnects. Returns a job_id "
             "immediately — do NOT wait; poll with poll_cua_job. Use for anything >~15 min (blocking "
             "run_on_cua would time out). For MLIP/materials work pass image='mlip' (pre-staged "
             "torch+CUDA+materials stack — instant start, no install, no libnvrtc error). Files under "
             "/cache persist. args: commands(one bash script), pip(space-sep), gpu(cpu|a10g|h100), "
             "image(''|mlip). Cost-bounded (counts against the CUA cap).",
             {"type": "object", "properties": {"commands": {"type": "string"}, "pip": {"type": "string"},
              "gpu": {"type": "string"}, "image": {"type": "string"}}, "required": ["commands"]},
             _run_on_cua_detached),
        Tool("poll_cua_job", "Check a detached job's CHECKED status (+ log tail). FREE/uncapped, and by "
             "default WAITS up to wait_s=120s for the job to finish before returning — so DON'T poll in a "
             "tight loop (that burns steps); one call already waits ~2 min. Raise wait_s for very long jobs. "
             "args: job_id, tail(int), wait_s(int, default 120; 0 = instant snapshot).",
             {"type": "object", "properties": {"job_id": {"type": "string"}, "tail": {"type": "integer"},
              "wait_s": {"type": "integer"}}, "required": ["job_id"]}, _poll_cua_job),
        Tool("pull_cache", "Copy a file a run_on_cua job wrote to the /cache volume into your LOCAL "
             "workspace (so a locally-run evaluator can use data prepared on the box). "
             "args: volume_path (path under the volume, e.g. 'prep/preds.csv'), filename (local name).",
             {"type": "object", "properties": {"volume_path": {"type": "string"}, "filename": {"type": "string"}},
              "required": ["volume_path", "filename"]}, _pull_cache),
        Tool("record_result", "Record a result/metric to remember.",
             {"type": "object", "properties": {"metric": {"type": "string"}, "note": {"type": "string"}},
              "required": ["metric"]}, _record_result),
        Tool("recall_skills", "Retrieve verified reusable skills from procedural memory for what you're "
             "about to do — COMPOSE these instead of re-deriving. args: query (what you need to do).",
             {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}, _recall_skills),
        Tool("add_skill", "Save a NEW reusable skill AFTER verifying it works (so future runs reuse it). "
             "args: name, description, code, when_to_use.",
             {"type": "object", "properties": {"name": {"type": "string"}, "description": {"type": "string"},
              "code": {"type": "string"}, "when_to_use": {"type": "string"}}, "required": ["name", "description", "code"]},
             _add_skill),
        Tool("recall_knowledge", "Load the distilled current-truth knowledge-state for a task (metric + "
             "validated constants, components + best values, strong/illegal building blocks, best result, "
             "open gaps, ruled-out dead-ends). args: task (the task name).",
             {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}, _recall_knowledge),
        Tool("finish", "Finish: best measured result, how measured, baseline, honest caveats. An "
             "INDEPENDENT referee audits your claim; if it vetoes, you must fix the objections and finish again.",
             {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
             _finish),
    ]

    goal = memory_preamble(task_id) + f"# TASK\n{task}\n"      # start WARM from prior runs' findings
    if a.link:
        goal += "\n# PROVIDED LINKS / SOURCES\n" + "\n".join(a.link) + "\n"

    print(f"[run_agent] model={a.model} budget=${a.budget} max_steps={a.max_steps}")
    out = agent.run(goal, tools=tools, max_steps=a.max_steps, budget_cap=a.budget, system=system)
    if not _ref["recorded"]:      # run ended without an accepted finish (budget/steps) -> still record the episode
        record_run(task_id, a.name, f"[no accepted finish; aborted={out['aborted']}]")
    print("\n===== AGENT RESULTS =====")
    for r in agent.results:
        print(f"  {r['metric']}  {('- ' + r['note']) if r['note'] else ''}")
    print(f"cost=${out['cost']:.4f}  aborted={out['aborted']}  transcript={out['transcript']}")


if __name__ == "__main__":
    main()
