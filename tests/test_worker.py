"""Layer 1 cheap test: run_worker over OpenEvolve on a trivial toy.

Proves: evolution runs + returns best_score, checkpoints are written, resume-from-checkpoint loads
prior state, and a broken worker fails gracefully (status set, no raise).

Needs OPENROUTER_API_KEY (source .env). Cheap: a few Flash-Lite iters on a 1-line toy.
Run:  set -a; source .env; set +a; uv run python tests/test_worker.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.worker import latest_checkpoint, run_worker

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


# Toy: evolve solution() to return ~1.0 (combined_score peaks at x=1.0).
INIT = """# EVOLVE-BLOCK-START
def solution():
    return 0.0
# EVOLVE-BLOCK-END

if __name__ == "__main__":
    print(solution())
"""
EVAL = """import importlib.util

def evaluate(program_path):
    spec = importlib.util.spec_from_file_location("prog", program_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    try:
        x = float(m.solution())
    except Exception:
        return {"combined_score": 0.0}
    return {"combined_score": max(0.0, 1.0 - abs(1.0 - x))}
"""

base = tempfile.mkdtemp(prefix="aa_worker_")
init_path = os.path.join(base, "initial_program.py")
eval_path = os.path.join(base, "evaluator.py")
open(init_path, "w").write(INIT)
open(eval_path, "w").write(EVAL)

# --- run 1: evolve a few iters ---
w1 = os.path.join(base, "w1")
r1 = run_worker(init_path, eval_path, workdir=w1, iterations=6, checkpoint_interval=2,
                num_islands=2, parallel_evaluations=2, wall_clock_timeout=240)
print("run1:", {k: r1[k] for k in ("status", "best_score", "best_program")})
check("run completes with status ok", r1["status"] == "ok", str(r1.get("error", "")))
check("best_score is a finite float in [0,1]",
      isinstance(r1["best_score"], (int, float)) and 0.0 <= float(r1["best_score"]) <= 1.0,
      f"score={r1['best_score']}")
check("best_program file exists", bool(r1["best_program"]) and os.path.exists(r1["best_program"]))

cp = latest_checkpoint(r1["out_dir"])
check("a checkpoint was written", cp is not None, f"checkpoint={cp}")

# --- run 2: resume from checkpoint ---
if cp:
    r2 = run_worker(init_path, eval_path, workdir=w1, iterations=9, checkpoint_interval=2,
                    num_islands=2, parallel_evaluations=2, resume_from=cp, wall_clock_timeout=240)
    log = open(r2["log"]).read()
    loaded = ("Resuming from checkpoint" in log) or ("Loading checkpoint" in log)
    print("run2:", {k: r2[k] for k in ("status", "best_score", "resumed")})
    check("resume run completes ok", r2["status"] == "ok", str(r2.get("error", "")))
    check("resume actually LOADED the checkpoint (log evidence)", loaded)
    check("resume best_score still valid", isinstance(r2["best_score"], (int, float)))

# --- crash resilience: broken initial program path -> failed, no raise ---
rbad = run_worker("/no/such/initial_program.py", eval_path,
                  workdir=os.path.join(base, "bad"), iterations=2, wall_clock_timeout=60)
check("broken worker returns gracefully (status failed/empty, no raise)",
      rbad["status"] in ("failed", "empty"), f"status={rbad['status']}")

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
