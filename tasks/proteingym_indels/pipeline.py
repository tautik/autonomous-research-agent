"""Minimal STUB pipeline (skeletal §6 contract): preprocess -> signal -> squeeze -> score.

In the stub only SQUEEZE is a real stage; preprocess = load bags, signal = none yet, score = grouped
Spearman. The full incremental contract (recompute only the changed stage, reuse cached stage
outputs) is Layer 2 — this stub exists so the gate "reproduce the known baseline" can run.

Reproduction targets (LESSONS.md): ProGen2-M (medium) single-model, full-66 grouped Spearman ~0.4658.
"""
import importlib.util
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tasks.proteingym_indels import data as D
from tasks.proteingym_indels.metric import grouped_average, load_reference, per_category

TASK_DIR = os.path.dirname(os.path.abspath(__file__))


def published_grouped(col, assays=None):
    """Grouped Spearman of a PUBLISHED score column (e.g. 'Progen2_medium', 'PoET') vs DMS_score.
    Validates the metric machinery against known numbers, independent of our bags/squeeze."""
    import pandas as pd
    from scipy.stats import spearmanr
    ref = load_reference()
    ids = assays or ref["DMS_id"].tolist()
    pa = {}
    for d in ids:
        df = pd.read_csv(os.path.join(D.SCORES, f"{d}.csv"))
        if col in df.columns:
            pa[d] = spearmanr(df["DMS_score"], df[col]).statistic
    return grouped_average(pa, ref)


def load_squeeze(program_path):
    spec = importlib.util.spec_from_file_location("candidate_squeeze", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.squeeze


def score_split(squeeze_fn, assays, models):
    """Run preprocess->squeeze->score for each assay; return {dms: per-assay spearman}."""
    per_assay = {}
    for d in assays:
        mdl, off, slen, y = D.assay_inputs(d, models)
        s = np.asarray(squeeze_fn(mdl, off, slen), dtype=np.float64)
        if s.shape[0] != len(y) or not np.all(np.isfinite(s)):
            per_assay[d] = 0.0
            continue
        rho = spearmanr(y, s).statistic
        per_assay[d] = 0.0 if np.isnan(rho) else float(rho)
    return per_assay


def grouped_score(squeeze_fn, assays, models):
    ref = load_reference()
    pa = score_split(squeeze_fn, assays, models)
    return grouped_average(pa, ref), per_category(pa, ref), pa


if __name__ == "__main__":
    ref = load_reference()
    all_assays = sorted(ref["DMS_id"].tolist())
    squeeze = load_squeeze(os.path.join(TASK_DIR, "surfaces", "squeeze", "initial_program.py"))

    print(f"models available: {D.list_models()}")
    print("\n[metric validation vs PUBLISHED columns — the stub gate]")
    print(f"  Progen2_medium = {published_grouped('Progen2_medium'):.4f}  (published 0.4647)")
    print(f"  PoET           = {published_grouped('PoET'):.4f}  (published 0.5169)")

    print("\n[our bags + seed squeeze — the un-tuned starting point]")
    g, cats, _ = grouped_score(squeeze, all_assays, ["medium"])
    print(f"  medium-only, full-66 = {g:.4f}  (> published 0.4647: no-length-norm + bidir, LESSONS §4)")
    for c, v in sorted(cats.items()):
        print(f"    {c:20s} {v:.4f}")
    g_ens, _, _ = grouped_score(squeeze, all_assays, D.list_models())
    print(f"  ensemble seed, full-66 = {g_ens:.4f}  (champion full-66 was 0.5157)")
