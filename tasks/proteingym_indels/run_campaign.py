"""Run the full §1 autonomous campaign on ProteinGym DMS-Indels.

The planner drives the squeeze surface across rounds, steering on inner-val, stopping via the
separate-family verifier / hard caps, opening sealed ONCE on the champion. Then we grade the champion
on ALL 66 assays for the headline number comparable to the prior ~0.5157 full-66.

Budget caps are RUNTIME ARGS. Run:
  set -a; source .env; set +a
  uv run python -m tasks.proteingym_indels.run_campaign --rounds 5 --worker-iters 30 --budget 5
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from core.planner import Planner
from tasks.proteingym_indels import data as D
from tasks.proteingym_indels.metric import load_reference
from tasks.proteingym_indels.pipeline import grouped_score, load_squeeze
from tasks.proteingym_indels.task import IndelTask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--worker-iters", type=int, required=True)
    ap.add_argument("--worker-max-iters", type=int, default=100)
    ap.add_argument("--budget", type=float, required=True, help="planner-side USD cap (runtime arg)")
    ap.add_argument("--wall-clock", type=float, default=7200)
    ap.add_argument("--target", type=float, default=None, help="inner-val target for success-stop")
    a = ap.parse_args()

    task = IndelTask()
    run_dir = os.path.join(ROOT, "runs", "campaign")
    planner = Planner(task, run_dir, max_rounds=a.rounds, max_wall_clock_s=a.wall_clock,
                      budget_cap=a.budget, worker_iters=a.worker_iters,
                      worker_max_iters=a.worker_max_iters, target=a.target)
    out = planner.run()
    print("\n===== CAMPAIGN RESULT =====")
    print({k: out.get(k) for k in ("status", "reason", "rounds", "tune", "inner_val", "sealed",
                                   "planner_spend")})

    # headline: grade champion on ALL 66 (comparable to prior ~0.5157 full-66)
    ref = load_reference()
    all_assays = sorted(ref["DMS_id"].tolist())
    g, cats, _ = grouped_score(load_squeeze(out["champion"]), all_assays, D.list_models())
    print(f"\nCHAMPION full-66 grouped Spearman = {g:.4f}   (prior reference ~0.5157; PoET 0.517)")
    for c, v in sorted(cats.items()):
        print(f"  {c:20s} {v:.4f}")
    print(f"\nhonest split note: tune/inner steered the search; sealed ({out.get('sealed')}) opened once.")


if __name__ == "__main__":
    main()
