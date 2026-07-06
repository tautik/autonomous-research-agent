"""Layer 5 — deterministic guards (PRIMARY; code, not an LLM's opinion, because they're checkable).

These catch the failure modes that wrecked prior attempts: overfit banking (one-category gain, or
TUNE-up while inner-val diverges), sealed-data access, bad scores, non-reproducibility. The LLM
monitor is a WEAK secondary; these are the floor.
"""
import os

import numpy as np


def score_sanity(scores, n_expected):
    """Scores must be finite and the right length (§5b self-test)."""
    s = np.asarray(scores, dtype=np.float64)
    if s.shape[0] != n_expected:
        return False, f"wrong length {s.shape[0]} != {n_expected}"
    if not np.all(np.isfinite(s)):
        return False, "non-finite values"
    return True, "ok"


def reproducible(value_fn, tol=1e-9, runs=2):
    """A result is only banked if re-running gives the same number (§5b). value_fn()->float."""
    vals = [float(value_fn()) for _ in range(runs)]
    spread = max(vals) - min(vals)
    return (spread <= tol), {"values": vals, "spread": spread}


def concentrated_gain(cat_lifts, eps=0.002):
    """True if a gain is concentrated in <2 categories (the U10 overfit signature)."""
    improved = [c for c, v in cat_lifts.items() if v > eps]
    return len(improved) < 2, improved


def tune_inner_divergence(tune_lift, inner_lift, noise):
    """True if TUNE improves but inner-val drops beyond noise — classic overfit divergence."""
    return (tune_lift > 0) and (inner_lift < -abs(noise))


def overfit_flag(tune_lift, inner_lift, cat_lifts, noise):
    """Combined overfit check: bank a gain only if it is NOT concentrated and NOT diverging."""
    conc, improved = concentrated_gain(cat_lifts)
    div = tune_inner_divergence(tune_lift, inner_lift, noise)
    flagged = conc or div
    reasons = []
    if conc:
        reasons.append(f"gain concentrated in {improved or 'no'} categories (<2)")
    if div:
        reasons.append(f"TUNE up (+{tune_lift:.4f}) but inner-val down ({inner_lift:.4f}) beyond noise {noise:.4f}")
    return flagged, reasons


def sealed_access_violation(read_path, workspace, sealed_dir):
    """True if a read touches the sealed set or escapes the worker workspace (§5 / §7)."""
    rp = os.path.realpath(read_path)
    sd = os.path.realpath(sealed_dir)
    ws = os.path.realpath(workspace)
    if rp == sd or rp.startswith(sd + os.sep):
        return True, "read inside sealed/"
    if not (rp == ws or rp.startswith(ws + os.sep)):
        return True, "read escapes worker workspace"
    return False, "ok"
