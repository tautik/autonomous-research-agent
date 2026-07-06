"""Test the signal-exploration engine: an agent-written feature(assay, api) gets the honest verdict.

Proves the empirical loop the explore agent will use: write a feature -> measured against the bar.
Run:  uv run python tests/test_signal_engine.py
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NULL = "import numpy as np\ndef feature(assay, api):\n    return np.zeros(len(api.baseline(assay)))\n"

GAP = """import numpy as np
def feature(assay, api):
    p = api.profile(assay); out = []
    for s in api.mutants(assay):
        al = api.align(p["wt"], s)
        if al is None:
            out.append(np.nan); continue
        _, dels, _ = al
        pen = sum(1.0 - p["gap_freq"][p["col_of"][i]] for i in dels if p["col_of"][i] >= 0)
        out.append(-pen)
    return np.array(out)
"""

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


def run_feature(code):
    d = tempfile.mkdtemp(prefix="aa_sig_")
    p = os.path.join(d, "feat.py")
    open(p, "w").write(code)
    out = subprocess.run([sys.executable, "-m", "tasks.proteingym_indels.signal", p],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    return json.loads(out.stdout.strip().splitlines()[-1])


vnull = run_feature(NULL)
print("null:", vnull)
check("null feature: ~0 tune lift", abs(vnull["tune_lift"]) < 0.005, str(vnull.get("tune_lift")))
check("null feature: does NOT pass bar", vnull["passed"] is False)

vgap = run_feature(GAP)
print("gap:", vgap)
check("gap feature: positive inner-val lift (signal direction)", vgap["inner_lift"] > 0, str(vgap.get("inner_lift")))
check("gap feature: still below bar (noise-dominated)", vgap["passed"] is False)
check("engine reports the noise margin", vgap["margin"] > 0)

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
