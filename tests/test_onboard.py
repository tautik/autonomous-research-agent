"""Layer 1.5 deterministic cheap test (NO network).

Proves: bags imported (66/model), 3-way split is disjoint + covers all 66 + >=1 TUNE per category,
sealed manifest exists, and a worker Sandbox physically CANNOT reach the sealed dir.

The MSA byte-exact + unzip-ok check is verified separately once the (large) download completes.
Run:  uv run python tests/test_onboard.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.sandbox import Sandbox

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


# --- bags ---
bags = os.path.join(ROOT, "data", "bags")
for m in ["base", "medium", "large", "small"]:
    n = len([f for f in os.listdir(os.path.join(bags, m)) if f.endswith(".npz")]) if os.path.isdir(os.path.join(bags, m)) else 0
    check(f"bags/{m} has 66 assays", n == 66, f"n={n}")

# --- split integrity ---
split = json.load(open(os.path.join(ROOT, "splits", "split.json")))
t, i, s = set(split["tune"]), set(split["inner_val"]), set(split["sealed"])
check("split covers all 66", len(t | i | s) == 66, f"union={len(t | i | s)}")
check("splits are disjoint (no leakage)", not (t & i) and not (t & s) and not (i & s))
check("tune has >=1 per category", all(c["tune"] >= 1 for c in split["by_category"].values()))
check("sealed is non-empty (one-shot final)", len(s) >= 1, f"n_sealed={len(s)}")

# --- sealed manifest exists, physically separate ---
man = os.path.join(ROOT, "sealed", "manifest.json")
check("sealed manifest exists outside any workspace", os.path.exists(man))

# --- a worker Sandbox CANNOT reach sealed/ ---
ws = Sandbox(os.path.join(ROOT, "runs", "_selftest", "workers", "w0", "workspace"))
blocked = False
try:
    # however many '..' it takes, this resolves to ROOT/sealed/manifest.json -> must be refused
    ws.safe("../../../../../sealed/manifest.json")
except ValueError:
    blocked = True
check("sandbox refuses to resolve a path into sealed/", blocked)

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
