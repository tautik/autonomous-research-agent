"""Signal-exploration engine: lets an agent TEST its own indel-signal idea against the honest bar.

The agent writes a pure function `feature(assay, api) -> per-mutant np.array` (aligned to the bag
rows). `evaluate_feature` combines it with the ProGen2-ensemble baseline (signed alpha fit on TUNE)
and applies the Spike-A bar: lift must clear the inner-val noise margin on BOTH tune and inner-val and
improve >=2 categories. SEALED is never exposed here.

CLI (used as a subprocess by the explore loop's test_signal tool):
  python -m tasks.proteingym_indels.signal <feature_file.py>   -> prints JSON verdict
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tasks.proteingym_indels import data as D
from tasks.proteingym_indels import msa as MSA
from tasks.proteingym_indels.metric import load_reference

REF = load_reference()
_U = dict(zip(REF["DMS_id"], REF["UniProt_ID"]))
_C = dict(zip(REF["DMS_id"], REF["Selection Type"]))
TUNE = open(os.path.join(ROOT, "splits", "tune.txt")).read().split()
INNER = open(os.path.join(ROOT, "splits", "inner_val.txt")).read().split()
MODELS = D.list_models()
_SC = os.path.join(ROOT, "data", "scores", "zero_shot_indels_scores")
_BASE = {}


class SignalAPI:
    """What an agent-written feature may use. Pure data access — NO sealed set, NO network."""
    AA_IDX = MSA.AA_IDX

    def baseline(self, assay):
        if assay not in _BASE:
            mdl, off, slen, y = D.assay_inputs(assay, MODELS)
            st = off[:-1]
            seg = (off[1:] - st).astype(np.float64)
            per = [(np.add.reduceat(m["fwd"], st) / seg + np.add.reduceat(m["rev"], st) / seg) / 2.0
                   for m in mdl.values()]
            _BASE[assay] = (np.mean(per, axis=0), y)
        return _BASE[assay][0]

    def mutants(self, assay):
        bag = D.load_bag(MODELS[0], assay)
        seqs = pd.read_csv(os.path.join(_SC, f"{assay}.csv"))["mutated_sequence"].values
        return seqs[bag["idx"]] if "idx" in bag else seqs

    def profile(self, assay):
        return MSA.profile(assay)

    def align(self, wt, mut):
        return MSA.align_indel(wt, mut)


API = SignalAPI()


def _z(x):
    x = np.asarray(x, dtype=np.float64)
    m, s = np.nanmean(x), np.nanstd(x)
    x = np.where(np.isfinite(x), x, m)
    return (x - m) / s if s > 0 else np.zeros_like(x)


def _grouped_rows(rows):
    df = pd.DataFrame(rows, columns=["u", "c", "v"]).dropna()
    return float(df.groupby(["u", "c"])["v"].mean().groupby(level=1).mean().mean())


def _rho(assay, scores):
    API.baseline(assay)            # ensure _BASE[assay] populated
    y = _BASE[assay][1]
    if scores is None or len(scores) != len(y) or not np.all(np.isfinite(scores)):
        return None
    r = spearmanr(y, scores).statistic
    return None if np.isnan(r) else float(r)


def _grouped_noise(pa, nboot=400, seed=0):
    rows = [(_U[a], _C[a], pa[a]) for a in pa]
    rng = np.random.default_rng(seed)
    bs = [_grouped_rows([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(nboot)]
    return _grouped_rows(rows), float(np.std(bs))


def _per_cat(pa):
    df = pd.DataFrame([(_U[a], _C[a], pa[a]) for a in pa], columns=["u", "c", "v"]).dropna()
    return {c: float(g.v.mean()) for c, g in df.groupby("c")}


def evaluate_feature(feature_fn, margin_k=1.0):
    """Honest bar applied to an arbitrary feature(assay, api)->per-mutant array."""
    feats = {a: np.asarray(feature_fn(a, API), dtype=np.float64) for a in TUNE + INNER}

    def base_pa(assays):
        return {a: r for a in assays if (r := _rho(a, API.baseline(a))) is not None}

    def cand_pa(assays, alpha):
        out = {}
        for a in assays:
            comb = _z(API.baseline(a)) + alpha * _z(feats[a])
            r = _rho(a, comb)
            if r is not None:
                out[a] = r
        return out

    bt, (g_bt, _) = base_pa(TUNE), (None, None)
    g_bt, _ = _grouped_noise(bt)
    bi = base_pa(INNER)
    g_bi, noise = _grouped_noise(bi)

    best = None
    for alpha in (-2., -1., -.5, -.25, -.1, .1, .25, .5, 1., 2.):
        pa = cand_pa(TUNE, alpha)
        g, _ = _grouped_noise(pa)
        if best is None or g > best[1]:
            best = (alpha, g, pa)
    alpha, g_ct, ct_pa = best
    g_ci, _ = _grouped_noise(cand_pa(INNER, alpha))

    tune_lift, inner_lift = g_ct - g_bt, g_ci - g_bi
    cb, cc = _per_cat(bt), _per_cat(ct_pa)
    cat_lift = {c: round(cc.get(c, 0) - cb.get(c, 0), 4) for c in cb}
    improved = sum(1 for v in cat_lift.values() if v > 0.002)
    margin = margin_k * noise
    passed = (inner_lift > margin) and (tune_lift > margin) and (improved >= 2)
    return {"alpha": alpha, "tune_base": round(g_bt, 4), "tune_cand": round(g_ct, 4),
            "tune_lift": round(tune_lift, 4), "inner_base": round(g_bi, 4), "inner_cand": round(g_ci, 4),
            "inner_lift": round(inner_lift, 4), "inner_noise": round(noise, 4), "margin": round(margin, 4),
            "cat_lift": cat_lift, "cats_improved": improved, "passed": bool(passed)}


def _load_feature(path):
    spec = importlib.util.spec_from_file_location("agent_feature", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.feature


if __name__ == "__main__":
    try:
        fn = _load_feature(sys.argv[1])
        print(json.dumps(evaluate_feature(fn)))
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}", "passed": False}))
