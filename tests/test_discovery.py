"""Tests the discovery skill's actual CODE recipe (error attribution + held-out marginal-value test):
a genuinely-informative candidate must show a POSITIVE held-out delta; pure noise must NOT. This is what
lets the agent keep a discovered signal only when it EARNS its place (no leakage).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.skills import SkillLibrary, seed_default_skills

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


# the skill is seeded and retrievable
lib = seed_default_skills(SkillLibrary(path="/tmp/_disc_skills.jsonl"))
sk = lib.get("diagnose_errors_and_test_signal")
check("discovery skill is seeded", sk is not None and "marginal_value" in sk["code"])
check("discovery skill is recalled for a plateau query", any(
    s["name"] == "diagnose_errors_and_test_signal" for s in lib.search("plateau find missing signal", k=5)))

# exec the skill's code and exercise its functions on synthetic data
ns = {}
exec(sk["code"], ns)
weak_slices, marginal_value = ns["weak_slices"], ns["marginal_value"]

# weak_slices: group 'C' has the highest error -> must rank first
df = pd.DataFrame({"grp": ["A", "A", "B", "B", "C", "C"], "err": [0.1, 0.2, 0.3, 0.2, 0.9, 0.8]})
ranked = weak_slices(df, "err", "grp")
check("weak_slices surfaces the worst group first", ranked.index[0] == "C")

# marginal_value: labels = base_signal + extra_signal + noise.
rng = np.random.default_rng(0)
n = 400
base_signal = rng.normal(size=n)
extra_signal = rng.normal(size=n)
labels = base_signal + extra_signal + 0.1 * rng.normal(size=n)
base = base_signal + 0.1 * rng.normal(size=n)          # a decent-but-incomplete predictor
good = extra_signal + 0.1 * rng.normal(size=n)          # supplies the MISSING piece
noise = rng.normal(size=n)                              # supplies nothing
idx = np.arange(n)
tune_idx, test_idx = idx[: n // 2], idx[n // 2:]


def score_fn(pred, ix):
    return spearmanr(pred[ix], labels[ix]).correlation


good_res = marginal_value(score_fn, base, good, tune_idx, test_idx)
noise_res = marginal_value(score_fn, base, noise, tune_idx, test_idx)
print(f"  (good candidate held-out delta={good_res['test_delta']:.4f}, noise delta={noise_res['test_delta']:.4f})")
check("a genuinely-informative signal shows POSITIVE held-out delta", good_res["test_delta"] > 0.02)
check("pure-noise signal shows ~no held-out gain", noise_res["test_delta"] < 0.02)
check("good signal beats noise signal on held-out delta", good_res["test_delta"] > noise_res["test_delta"])

print(f"\n[PASS] test_discovery — {n_pass} checks")
