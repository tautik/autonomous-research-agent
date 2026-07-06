"""Run the autonomous campaign on MatBench Discovery THROUGH the task-agnostic Planner.

The planner drives the `ensemble` surface across rounds: it steers the inference recipe (how to combine
the frozen non-#1 models' predicted hull distances) on the TUNE slice, guards against overfit on
INNER_VAL, stops via the verifier / hard caps, and opens SEALED ONCE on the champion. The scored metric
is the leaderboard F1 (threshold 0) via the OFFICIAL scorer — the inference-movable 50% of CPS. κ_SRME
(the frozen 40%) is reported separately, never spoofed.

This makes the F1-lever result GENUINELY agent-driven (the core deliverable), distinct from the manual
κ_SRME feasibility spike. Budget caps are RUNTIME ARGS. Run:
  set -a; source .env; set +a
  uv run --with-editable vendor/matbench-discovery python -m tasks.matbench_discovery.run_campaign \
      --rounds 4 --worker-iters 20 --budget 3
Add --full for the headline run on all Unique Prototypes (set MBD_FULL=1); default is the fast subset.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from core.planner import Planner
from tasks.matbench_discovery.task import MatBenchDiscoveryTask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--worker-iters", type=int, default=20)
    ap.add_argument("--worker-max-iters", type=int, default=100)
    ap.add_argument("--budget", type=float, default=3.0, help="planner-side USD cap (runtime arg)")
    ap.add_argument("--wall-clock", type=float, default=3600)
    ap.add_argument("--target", type=float, default=None, help="inner-val F1 target for success-stop")
    ap.add_argument("--full", action="store_true", help="use ALL Unique Prototypes (MBD_FULL=1)")
    ap.add_argument("--planner-model", default="openai/gpt-5-mini",
                    help="brain model: DECIDE + discover + self-author levers")
    ap.add_argument("--mutator-model", default=None,
                    help="worker/evolution model (else MUTATOR_MODEL env, else Flash-Lite)")
    ap.add_argument("--islands", type=int, default=None, help="override worker num_islands (search width)")
    ap.add_argument("--parallel-evals", type=int, default=2, help="concurrent candidate evals per worker")
    a = ap.parse_args()
    if a.full:
        os.environ["MBD_FULL"] = "1"
    if a.mutator_model:
        os.environ["MUTATOR_MODEL"] = a.mutator_model     # worker reads this (runtime arg, not hardcoded)

    task = MatBenchDiscoveryTask()
    run_dir = os.path.join(ROOT, "runs", "matbench_campaign")
    planner = Planner(task, run_dir, max_rounds=a.rounds, max_wall_clock_s=a.wall_clock,
                      budget_cap=a.budget, worker_iters=a.worker_iters,
                      worker_max_iters=a.worker_max_iters, target=a.target,
                      planner_model=a.planner_model, num_islands=a.islands or 2,
                      parallel_evaluations=a.parallel_evals)
    out = planner.run()
    print("\n===== MATBENCH CAMPAIGN RESULT =====")
    print({k: out.get(k) for k in ("status", "reason", "rounds", "tune", "inner_val", "sealed",
                                   "planner_spend")})

    # headline: report the champion F1 + honest CPS proxy (κ_SRME folded as a frozen constant).
    from tasks.matbench_discovery.pipeline import cps_proxy
    if out.get("champion"):
        print("\nCHAMPION F1 (sealed) =", round(out.get("sealed", 0.0), 4),
              "  (seed ensemble ~0.9347; #1 EqFlashV2 F1=0.929)")
        cp = cps_proxy(out.get("sealed", 0.0))
        print("honest CPS (exact site formula, κ from cross-run store):", cp)
        verdict = "EDGES #1" if cp["beats_1"] else "below #1"
        print(f"\n-> CPS {cp['cps']} vs #1 {cp['cps_1']} = {verdict}. κ={cp['kappa_srme']} ({cp['kappa_srme_source']}); "
              f"RMSD is a proxy (the one component not yet measured for the ensemble).")


if __name__ == "__main__":
    main()
