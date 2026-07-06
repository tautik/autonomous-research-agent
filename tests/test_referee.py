"""Tests for the independent referee (maker!=checker on the result) + cross-run memory glue.

The LLM calls are stubbed so this is deterministic + offline. Covers: audit approve/veto/fail-open,
memory_preamble assembly, and record_run writing episodic + distilled semantic memory.
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import referee
from core.experience import Experience
from core.knowledge import Knowledge
from core.reflect import memory_preamble, record_run

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


# ---- referee.audit ----
def approve_call(model, system, user):
    return '{"approved": true, "objections": [], "verdict": "clean"}'


def veto_call(model, system, user):
    return 'noise before {"approved": false, "objections": ["margin 0.0015 < reproduction error 0.005"], "verdict": "inside noise"} trailing'


def raise_call(model, system, user):
    raise RuntimeError("no api")


v = referee.audit("task", "claim", call_fn=approve_call)
check("audit approves clean claim", v["approved"] is True and v["objections"] == [])

v = referee.audit("task", "claim", call_fn=veto_call)
check("audit vetoes noise-margin claim", v["approved"] is False)
check("audit extracts JSON from messy output + keeps objection", any("reproduction error" in o for o in v["objections"]))

v = referee.audit("task", "claim", call_fn=raise_call)
check("audit fails OPEN when referee unavailable (never wedge a run)", v["approved"] is True and v.get("unavailable"))


# ---- memory_preamble + record_run (isolated temp stores) ----
with tempfile.TemporaryDirectory() as d:
    exp_path = os.path.join(d, "experience.jsonl")
    k_dir = os.path.join(d, "knowledge")
    tid = "unit_task"

    # nothing stored yet -> empty preamble
    check("preamble empty with no memory", memory_preamble(tid, exp_path=exp_path, k_dir=k_dir) == "")

    # record a measured value + a run into episodic
    Experience(path=exp_path, task=tid).measured("run1", "spearman", 0.513, note="legal consensus")
    Experience(path=exp_path, task=tid).failure("run1", "beat PoET via PLM consensus", "signal-bound: needs MSA")

    pre = memory_preamble(tid, exp_path=exp_path, k_dir=k_dir)
    check("preamble now includes episodic prior findings", "episodic" in pre and "0.513" in pre)
    check("preamble includes ruled-out/failure", "signal-bound" in pre or "MSA" in pre)

    # record_run with a stub distiller -> writes episodic run + semantic knowledge
    def distill_call(system, user):
        return json.dumps({"best_result": {"value": 0.513, "note": "legal zero-shot consensus"},
                           "ruled_out": ["PLM consensus tops at 0.513; wall = MSA-conditioning"],
                           "open_gaps": ["legal MSA/structure-conditioned indel scorer"]})

    d0 = record_run(tid, "run2", "we got 0.513, did not beat PoET 0.517", exp_path=exp_path, k_dir=k_dir, call_fn=distill_call)
    check("record_run returns distilled dict", d0 and d0["best_result"]["value"] == 0.513)
    check("record_run appended an episodic run record", Experience(path=exp_path, task=tid).summary()["prior_runs"] >= 1)

    krender = Knowledge(tid, dir=k_dir).render()
    check("knowledge-state now carries the distilled best result", "0.513" in krender)
    check("knowledge-state now carries the ruled-out wall", "MSA" in krender)

    # preamble after distillation includes the semantic knowledge-state
    pre2 = memory_preamble(tid, exp_path=exp_path, k_dir=k_dir)
    check("preamble now includes semantic knowledge-state", "semantic" in pre2 and "MSA" in pre2)

print(f"\n[PASS] test_referee — {n_pass} checks")
