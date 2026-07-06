"""Layer 5 test: deterministic recorder (crash-surviving replay) + guards. No network.

Run:  uv run python tests/test_observability.py
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import guards as G
from core.recorder import Recorder

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


# --- recorder: append + crash-surviving replay ---
rd = tempfile.mkdtemp(prefix="aa_rec_")
r = Recorder(rd)
r.record("round", n=0, decision="attack squeeze")
r.record("score", basis="inner_val", score=0.45)
r.record("score", basis="inner_val", score=0.47)
r2 = Recorder(rd)  # fresh instance = simulate a crash + reload from disk
check("recorder replays from disk after 'crash'", len(r2.events()) == 3)
check("recorder filters by kind", len(r2.events("score")) == 2)
check("recorder tracks best inner-val", r2.best_score("inner_val") == 0.47)

# --- score sanity ---
ok, _ = G.score_sanity([0.1, 0.2, 0.3], 3)
check("score_sanity passes good scores", ok)
bad, _ = G.score_sanity([0.1, float("nan"), 0.3], 3)
check("score_sanity catches non-finite", not bad)
wrong, _ = G.score_sanity([0.1, 0.2], 3)
check("score_sanity catches wrong length", not wrong)

# --- reproducibility ---
ok, _ = G.reproducible(lambda: 0.4914)
check("reproducible passes a stable value", ok)
flap = iter([0.49, 0.51])
bad, _ = G.reproducible(lambda: next(flap))
check("reproducible catches a flapping value", not bad)

# --- overfit ---
conc, _ = G.concentrated_gain({"A": 0.05, "B": 0.0, "C": -0.01, "D": 0.0})
check("concentrated_gain flags one-category gain", conc)
spread, _ = G.concentrated_gain({"A": 0.03, "B": 0.02, "C": 0.0, "D": 0.0})
check("concentrated_gain passes broad gain", not spread)
flagged, reasons = G.overfit_flag(0.02, -0.05, {"A": 0.05, "B": 0.0, "C": 0.0, "D": 0.0}, noise=0.01)
check("overfit_flag fires on concentrated + diverging gain", flagged, str(reasons))
clean, _ = G.overfit_flag(0.02, 0.018, {"A": 0.02, "B": 0.015, "C": 0.01, "D": 0.0}, noise=0.01)
check("overfit_flag passes a healthy broad gain", not clean)

# --- sealed access ---
ws = os.path.join(rd, "workers", "w0", "workspace")
sealed = os.path.join(rd, "sealed")
v, _ = G.sealed_access_violation(os.path.join(sealed, "manifest.json"), ws, sealed)
check("sealed_access_violation flags a sealed read", v)
v2, _ = G.sealed_access_violation(os.path.join(ws, "ok.txt"), ws, sealed)
check("sealed_access_violation allows in-workspace read", not v2)
v3, _ = G.sealed_access_violation("/etc/passwd", ws, sealed)
check("sealed_access_violation flags an out-of-workspace read", v3)

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
