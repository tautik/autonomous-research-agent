"""Proves the general ENSEMBLE-SURFACE capability is task-agnostic + correct-by-construction.

No matbench, no LLM, no GPU: a synthetic component with 3 differently-biased "models" whose mean cancels
the bias. The generated surface's evaluator must (1) run, (2) score the seed (mean) by the component's
own metric, (3) have that ensemble beat every single model — proving the machinery is real and general.
Also checks the planner AUTO-instantiates it for a task that exposes a component_spec (no LLM authoring).
Run:  uv run python tests/test_ensemble_surface.py
"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.ensemble_surface import ComponentSpec, make_ensemble_surface
from core.planner import Planner

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


# --- a SYNTHETIC component (not matbench): 3 biased models, mean cancels bias ---
SYNTH = os.path.join(ROOT, "_synth_component.py")
open(SYNTH, "w").write('''
import numpy as np
_TRUTH = np.array([1.0, 2.0, 3.0, 4.0])
def loader():
    return {"m1": _TRUTH + np.array([0.5, -0.5, 0.5, -0.5]),
            "m2": _TRUTH + np.array([-0.4, 0.4, -0.4, 0.4]),
            "m3": _TRUTH + np.array([0.1, 0.1, -0.1, -0.1])}
def scorer(combined):
    import numpy as np
    return float(np.mean(np.abs(np.asarray(combined, dtype=float) - _TRUTH)))  # MAE, lower=better
''')

spec = ComponentSpec("synth", "_synth_component:loader", "_synth_component:scorer", direction="min")
surface = make_ensemble_surface(spec, os.path.join(ROOT, "runs", "_ens_test"))
check("surface generated (seed + evaluator files exist)",
      os.path.exists(surface.initial_program) and os.path.exists(surface.evaluator), surface.stage)

# load the GENERATED evaluator and score the seed (mean) — no worker needed
espec = importlib.util.spec_from_file_location("gen_ev", surface.evaluator)
ev = importlib.util.module_from_spec(espec)
espec.loader.exec_module(ev)
res = ev.evaluate(surface.initial_program)
score = res["combined_score"] if isinstance(res, dict) else res.metrics["combined_score"]
check("evaluator returns a real finite score", np.isfinite(score) and score > -1e8, f"score={score}")

import _synth_component as sc
singles = {k: sc.scorer(v) for k, v in sc.loader().items()}
ens_mae = -score      # direction=min was negated
check("ensemble metric BEATS every single model (mean cancels bias)",
      all(ens_mae < s for s in singles.values()), f"ensemble MAE={ens_mae:.4f}  singles={ {k: round(v,3) for k,v in singles.items()} }")

# --- planner AUTO-instantiates it for a task exposing component_spec (no LLM) ---
class SpecTask:
    name = "synth_task"
    def inner_noise(self):
        return 0.01
    def surfaces(self):
        return []
    def component_spec(self, name):
        return spec if name == "synth" else None

EXP = os.path.join(ROOT, "runs", "_ens_exp.jsonl")
if os.path.exists(EXP):
    os.remove(EXP)
p = Planner(SpecTask(), os.path.join(ROOT, "runs", "_ens_planner"), max_rounds=1, experience_path=EXP)
stage = p.author_surface({"name": "synth", "gap": 0.1})
check("planner auto-instantiated the ensemble surface (correct-by-construction, no LLM)",
      stage == "ens_synth" and len(p._authored) == 1, f"-> {stage}")
check("recorded as ensemble_surface (not LLM authoring)",
      (p.rec.last("author") or {}).get("status") == "ensemble_surface")

os.remove(SYNTH)
print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
