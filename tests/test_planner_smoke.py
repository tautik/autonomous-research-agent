"""Layer 3 smoke: the planner loop runs end-to-end on the real task (cheap: 1 round, tiny iters).

Proves the wiring: ORIENT validates the baseline, a worker runs, inner-val is measured, events are
recorded, the ledger logs [MEASURED], sealed is opened exactly once. Not a convergence run.
Run:  set -a; source .env; set +a; uv run python tests/test_planner_smoke.py
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.planner import Planner
from tasks.proteingym_indels.task import IndelTask

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


run_dir = os.path.join(ROOT, "runs", "_planner_smoke")
if os.path.exists(run_dir):
    shutil.rmtree(run_dir)

task = IndelTask()
p = Planner(task, run_dir, max_rounds=1, budget_cap=1.0, worker_iters=4, worker_max_iters=8,
            decide_fn=lambda surfaces, hist: surfaces[0])   # fixed stage = cheap + deterministic
out = p.run()
print("planner out:", {k: out.get(k) for k in ("status", "reason", "rounds", "inner_val", "tune", "sealed")})

check("planner completed", out["status"] == "done", out.get("reason", ""))
check("ORIENT validated the evaluator (baseline reproduced)",
      p.rec.last("orient") and p.rec.last("orient")["validated"])
check("at least one round ran", out["rounds"] >= 1)
check("inner-val champion is a finite score", isinstance(out["inner_val"], float) and 0 < out["inner_val"] < 1)
check("sealed opened exactly once (final event present)", p.rec.last("final") is not None
      and isinstance(out["sealed"], float))
check("recorder logged round + score events", len(p.rec.events("round")) >= 1 and len(p.rec.events("score")) >= 2)
check("ledger has MEASURED entries (incl. baseline + final)", len(p.ledger.entries("MEASURED")) >= 2)

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
