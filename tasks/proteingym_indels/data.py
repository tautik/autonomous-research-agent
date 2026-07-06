"""Data access for the indel proving ground: frozen ProGen2 bags + ground-truth labels.

A bag (.npz) holds: fwd/rev (1D per-token log-probs, concatenated over all mutants), off (int64
[N+1] offsets so mutant i's tokens are [off[i]:off[i+1]]), slen (int32 [N] residue length), idx
(int64 [N] row index into the label CSV). All ProGen2 sizes share off/slen/idx (same tokenizer).
"""
import functools
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BAGS = os.path.join(ROOT, "data", "bags")
SCORES = os.path.join(ROOT, "data", "scores", "zero_shot_indels_scores")


def list_models():
    return sorted(d for d in os.listdir(BAGS) if os.path.isdir(os.path.join(BAGS, d)))


@functools.lru_cache(maxsize=None)
def load_bag(model, dms):
    return dict(np.load(os.path.join(BAGS, model, f"{dms}.npz")))


@functools.lru_cache(maxsize=None)
def load_labels(dms):
    return pd.read_csv(os.path.join(SCORES, f"{dms}.csv"))["DMS_score"].values


def assay_inputs(dms, models):
    """Return (models_dict, off, slen, y) ready for a squeeze, with labels aligned to bag rows."""
    bags = {m: load_bag(m, dms) for m in models}
    ref = bags[models[0]]
    off, slen = ref["off"], ref["slen"]
    y = load_labels(dms)
    y = y[ref["idx"]] if "idx" in ref else y
    mdl = {m: {"fwd": bags[m]["fwd"], "rev": bags[m]["rev"]} for m in models}
    return mdl, off, slen, y
