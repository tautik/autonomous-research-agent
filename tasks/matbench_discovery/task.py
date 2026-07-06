"""MatBench Discovery task interface — the ONLY task-specific glue the (task-agnostic) planner consumes.

Implements the SAME contract as the proteingym IndelTask, so `run_agent.py` / the Planner can drive
MatBench Discovery end-to-end with NO change to the core loop — the point of this file is to make the
run genuinely AGENT-DRIVEN (not builder-driven by hand):

  reproduce_baseline() -> {name, value, known, validated}   # ORIENT gate
  seed_program() -> path ;  surfaces() -> [Surface]
  score(program, split, detailed=False) -> F1 (or (F1, {}, {}))
  cat_lifts(cand, champ) -> {model: standalone-F1 lift}
  inner_noise() -> float                                     # bootstrap F1 std on inner_val
  open_sealed(program) -> F1                                 # one-shot final

The scored metric is the leaderboard's INFERENCE-MOVABLE sub-score (F1 at threshold 0) on WBM Unique
Prototypes; κ_SRME (40% of CPS) is a FROZEN per-model phonon property reported separately (see
pipeline.cps_proxy), NOT spoofed here. Honest ORIENT: we reproduce TACE's PUBLISHED F1 (~0.928) from
raw preds — a real leaderboard number — as the evaluator-validation gate.
"""
import os

import numpy as np

from core.pipeline import Surface

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
ENS = os.path.join(TASK_DIR, "surfaces", "ensemble")

TACE_PUBLISHED_F1 = 0.928       # TACE-OAM-RRA-Preview published F1 on Unique Prototypes


class MatBenchDiscoveryTask:
    name = "matbench_discovery"

    def task_md(self):
        return open(os.path.join(TASK_DIR, "TASK.md")).read()

    # ---- ORIENT: reproduce a PUBLISHED leaderboard F1 from raw preds (validate the scorer) ----
    def reproduce_baseline(self):
        from tasks.matbench_discovery import data as D
        from tasks.matbench_discovery.pipeline import BASE_MODEL, build_preds, f1_of
        df, each_true = D.load_wbm_slice("all")
        preds = build_preds(df, each_true, [BASE_MODEL])
        f1 = f1_of(each_true, preds[BASE_MODEL]) if BASE_MODEL in preds else 0.0
        # subset sampling shifts F1 slightly; validate to a tolerance that still confirms the scorer.
        validated = abs(f1 - TACE_PUBLISHED_F1) < 0.01
        return {"name": f"{BASE_MODEL} F1 on WBM Unique Prototypes (reproduce published)",
                "value": round(f1, 4), "known": TACE_PUBLISHED_F1, "validated": validated,
                "method": "official stable_metrics on raw published preds"}

    def surfaces(self):
        # TWO levers: 'ensemble' moves F1 (energy-ensembling, free/no-GPU) and 'kappa' moves κ_SRME
        # (force-ensembling through phono3py, heavy/GPU via the Remote Evaluator). The planner's
        # discover() step decides which one is actually binding the composite and navigates there.
        KAP = os.path.join(TASK_DIR, "surfaces", "kappa")
        return [Surface("ensemble", "ensemble",
                        os.path.join(ENS, "initial_program.py"),
                        os.path.join(ENS, "evaluator.py")),
                Surface("kappa", "kappa",
                        os.path.join(KAP, "initial_program.py"),
                        os.path.join(KAP, "evaluator.py"))]

    # ---- DISCOVER-WHAT'S-LEFT: decompose the composite (CPS) so the planner can navigate to the
    # binding constraint on its own. F1 (higher=better) we already lead; κ_SRME (lower=better) is
    # the frozen per-model phonon property still behind #1 — the honest remaining gap. Each entry
    # names the SURFACE that could move it, so the planner knows where to go. ----
    def residual(self, champion):
        from core.experience import Experience
        from tasks.matbench_discovery.pipeline import BASE_MODEL, F1_1, KAPPA_1, KAPPA_SRME, RMSD_1
        # Decompose the composite (CPS = 50% F1 + 40% κ_SRME + 10% RMSD) so the agent discovers which
        # component is STILL open and navigates / self-authors a lever for it. The ACHIEVED values are
        # NOT hardcoded — they come from the cross-run experience store (what PRIOR RUNS measured); we
        # fall back to a live F1 score and single-model reference values when a run hasn't measured yet.
        measured = Experience(task=self.name).summary()["measured"]
        f1 = measured.get("f1")
        if f1 is None and champion:
            f1 = self.score(champion, "inner_val")   # measure the current champion rather than assume
        kappa = measured.get("kappa_srme", KAPPA_SRME[BASE_MODEL])   # κ run stored it; else single-model
        if f1 is None:
            # nothing measured and no champion yet → F1 is UNMEASURED (an OPEN gap), NOT #1's value.
            # Silently using F1_1 would make the F1 gap look already-solved — the same dishonesty we
            # deliberately avoid for RMSD below.
            gaps = [{"name": "f1", "achieved": None, "target": F1_1, "gap": round(F1_1, 4),
                     "surface": "ensemble", "direction": "max", "unmeasured": True}]
        else:
            gaps = [{"name": "f1", "achieved": round(f1, 4), "target": F1_1,
                     "gap": round(F1_1 - f1, 4), "surface": "ensemble", "direction": "max"}]
        gaps.append({"name": "kappa_srme", "achieved": round(kappa, 4), "target": KAPPA_1,
                     "gap": round(kappa - KAPPA_1, 4), "surface": "kappa", "direction": "min"})
        # RMSD: report the TRUTH. If no run has MEASURED the ensemble's RMSD, it is UNMEASURED -> treat as
        # an OPEN gap (not silently filled with a single-model proxy that would hide it). This keeps
        # discover() honest: the agent sees "RMSD is unknown, go measure it" instead of "already solved".
        rmsd = measured.get("rmsd")
        if rmsd is None:
            gaps.append({"name": "rmsd", "achieved": None, "target": RMSD_1, "gap": round(RMSD_1, 4),
                         "surface": None, "direction": "min", "unmeasured": True})
        else:
            gaps.append({"name": "rmsd", "achieved": round(rmsd, 4), "target": RMSD_1,
                         "gap": round(rmsd - RMSD_1, 4), "surface": None, "direction": "min"})
        return gaps

    def seed_program(self):
        return os.path.join(ENS, "initial_program.py")

    # ---- score a recipe on a split (F1 at threshold 0 via the official scorer) ----
    def score(self, program, split, detailed=False):
        from tasks.matbench_discovery import data as D
        from tasks.matbench_discovery.pipeline import load_ensemble, score_recipe
        df, each_true = D.load_wbm_slice(split)
        f1 = score_recipe(load_ensemble(program), df, each_true)
        return (f1, {}, {}) if detailed else f1

    # ---- overfit guard channel: per-model standalone-F1 lift (candidate vs champion is a no-op here,
    # so we report how far the ensemble beats each single model on TUNE — concentration signal) ----
    def cat_lifts(self, cand, champ):
        from tasks.matbench_discovery import data as D
        from tasks.matbench_discovery.pipeline import RUNNABLE, build_preds, f1_of, load_ensemble, score_recipe
        df, each_true = D.load_wbm_slice("tune")
        preds = build_preds(df, each_true, RUNNABLE)
        cand_f1 = score_recipe(load_ensemble(cand), df, each_true)
        return {m: cand_f1 - f1_of(each_true, preds[m]) for m in preds}

    # ---- inner-val noise: bootstrap std of the seed recipe's F1 on inner_val ----
    def inner_noise(self, nboot=200, seed=0):
        from tasks.matbench_discovery import data as D
        from tasks.matbench_discovery.pipeline import build_preds, f1_of, load_ensemble
        import pandas as pd
        df, each_true = D.load_wbm_slice("inner_val")
        preds = build_preds(df, each_true)
        ep = np.asarray(load_ensemble(self.seed_program())(preds), dtype=np.float64)
        et = each_true.to_numpy()
        idx = each_true.index
        rng = np.random.default_rng(seed)
        n = len(et)
        bs = []
        for _ in range(nboot):
            j = rng.integers(0, n, n)
            bs.append(f1_of(pd.Series(et[j], index=idx[j]), pd.Series(ep[j], index=idx[j])))
        return float(np.std(bs))

    def open_sealed(self, program):
        return self.score(program, "sealed")
