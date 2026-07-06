"""MatBench Discovery pipeline — the SCORED surface the planner/agent drives.

Mirrors the proteingym `pipeline.py` contract. The "program" being evolved is an INFERENCE RECIPE:
a Python file exposing `ensemble(preds) -> each_pred` inside EVOLVE-BLOCK markers, where `preds` is
{model_label: predicted-energy-above-hull Series} for the frozen (non-#1) runnable models. The agent
searches over HOW to combine frozen models' predictions (weights, trimming, robust averaging) — all
inference-only, no training, which is exactly the leaderboard rule.

The scored quantity is the leaderboard's movable sub-score: **F1 of stable/unstable at threshold 0**
on a split of WBM Unique Prototypes (the honest OOD ranking basis). κ_SRME (40% of CPS) is a frozen
per-model phonon property — energy ensembling cannot move it — so we do NOT pretend to optimize it
here; we fold each model's PUBLISHED κ_SRME as a constant when reporting a CPS proxy (see `cps_proxy`).
This keeps the agent honest: it can genuinely top the F1 column via ensembling; the record hinges on a
separate κ_SRME protocol lever (the GPU spike), which stays a distinct, separately-reported question.

Threshold calibration is DELIBERATELY not a lever: `classify_stable` applies the threshold to BOTH
pred and ground truth (redefining "stable"), so tuning it scores an easier problem — an illegitimate
gain. Leaderboard F1 is fixed at threshold 0, and so is ours.
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

TASK_DIR = os.path.dirname(os.path.abspath(__file__))

# Runnable frozen models BELOW #1 (verified downloadable + ASE-runnable, no training). Labels are the
# leaderboard display labels used as prediction columns by load_df_wbm_with_preds.
RUNNABLE = ["TACE-OAM-RRA-Preview", "EquiformerV3+DeNS-OAM", "PET-OAM-XL"]
BASE_MODEL = "TACE-OAM-RRA-Preview"        # #2, our legal base (0.905 CPS, +0.002 from #1)

# Published κ_SRME (lower=better) for the runnable models — a FROZEN phonon property, NOT touched by
# energy ensembling. Used ONLY to report an honest CPS proxy alongside the F1 sub-score we can move.
# (Source: leaderboard / CONTEXT.md findings, verified 2026-07-01. TACE 0.101; #1 EqFlashV2 0.094.)
KAPPA_SRME = {"TACE-OAM-RRA-Preview": 0.101, "EquiformerV3+DeNS-OAM": 0.115, "PET-OAM-XL": 0.128}
KAPPA_1 = 0.094                            # #1 EqFlashV2 κ_SRME, for gap reporting
F1_1 = 0.929                               # #1 EqFlashV2 F1 on Unique Prototypes, for gap reporting
RMSD_1 = 0.0577                            # #1 EqFlashV2 geometry-optimization RMSD (unitless, reference)
RMSD_BASE = 0.0576                          # TACE's published single-model RMSD (fallback reference)
# NOTE: the ensemble's ACHIEVED values (F1 / κ / RMSD) are NOT hardcoded here — they are read from the
# cross-run experience store (core.experience), i.e. whatever PRIOR RUNS actually measured. See
# task.residual(). This keeps findings agent-produced-and-stored, never pasted into source.


def load_ensemble(program_path):
    """Load the `ensemble(preds)->each_pred` callable from an evolved recipe program."""
    spec = importlib.util.spec_from_file_location("candidate_recipe", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ensemble


def _each_pred_columns(df, each_true, models):
    """Convert each model's predicted-FORMATION-energy column to predicted energy-above-hull.
    each_pred = e_form_pred - e_form_hull, where e_form_hull = e_form_dft - each_true (DFT hull)."""
    e_form_dft = df["e_form_per_atom_mp2020_corrected"]
    e_form_hull = e_form_dft - each_true
    out = {}
    for m in models:
        if m in df.columns:
            out[m] = df[m] - e_form_hull
    return out


def build_preds(df, each_true, models=RUNNABLE):
    """{model_label: predicted-energy-above-hull Series} for available runnable models on df's rows."""
    return _each_pred_columns(df, each_true, models)


def f1_of(each_true, each_pred):
    """Leaderboard F1 (threshold 0) via the OFFICIAL scorer — this is what validates our numbers."""
    from matbench_discovery.metrics.discovery import stable_metrics
    return float(stable_metrics(each_true, each_pred)["F1"])


def score_recipe(ensemble_fn, df, each_true, models=RUNNABLE):
    """Run the recipe over df: ensemble the per-model each_pred, return leaderboard F1 (threshold 0)."""
    preds = build_preds(df, each_true, models)
    if not preds:
        return 0.0
    ep = np.asarray(ensemble_fn(preds), dtype=np.float64)
    if ep.shape[0] != len(each_true) or not np.all(np.isfinite(ep)):
        return 0.0
    return f1_of(each_true, pd.Series(ep, index=each_true.index))


def cps_proxy(f1, base_model=BASE_MODEL):
    """HONEST CPS via the EXACT site formula (0.5·F1 + 0.4·max(0,1−κ/2) + 0.1·(RMSD_BASELINE−RMSD)/BASELINE),
    reading the ensemble's MEASURED κ (and RMSD) from the cross-run experience store when a prior run has
    recorded them — so the campaign's own output matches its memory (no stale 'κ is frozen' framing).
    Falls back to the base model's single-model κ / RMSD if nothing is stored yet. RMSD is a proxy until an
    ensemble geo-opt run measures it; F1 and κ come from official scorers."""
    from core.experience import Experience
    m = Experience(task="matbench_discovery").summary()["measured"]
    kappa = m.get("kappa_srme", KAPPA_SRME.get(base_model))
    rmsd = m.get("rmsd", RMSD_BASE)
    B = 0.15                                   # RMSD_BASELINE (matbench-discovery site)
    cps = 0.5 * f1 + 0.4 * max(0.0, 1 - kappa / 2) + 0.1 * max(0.0, (B - rmsd) / B)
    cps_1 = 0.5 * F1_1 + 0.4 * max(0.0, 1 - KAPPA_1 / 2) + 0.1 * max(0.0, (B - RMSD_1) / B)
    kappa_measured = "kappa_srme" in m
    rmsd_measured = "rmsd" in m
    # This is a STEERING proxy, not a validated headline: κ/RMSD may come from the cross-run store or a
    # single-model fallback (a recalled number is a HYPOTHESIS — re-measure before reporting). `validated`
    # is True only when every component was actually measured (not a fallback / not the RMSD proxy).
    return {"f1": round(f1, 4), "kappa_srme": round(kappa, 4),
            "kappa_srme_source": "measured (store)" if kappa_measured else "single-model fallback",
            "rmsd": round(rmsd, 4), "rmsd_source": "measured (store)" if rmsd_measured else "proxy fallback",
            "cps": round(cps, 4), "cps_1": round(cps_1, 4), "beats_1": bool(cps > cps_1),
            "proxy": True, "validated": bool(kappa_measured and rmsd_measured),
            "note": "STEERING PROXY — F1 from official scorer; κ/RMSD may be store/fallback. Re-measure "
                    "κ and RMSD on real data before reporting any CPS as a headline."}
