"""General, correct-by-construction ENSEMBLE-SURFACE capability (task-agnostic).

The recurring lever across tasks: for a composite objective, when one component is weak, COMBINE the
available frozen models' predictions for that component and score by the component's official metric.
Rather than hand-write one script per component (matbench-specific) or have the LLM guess an evaluator
(brittle), this generates a PARAMETERIZED surface the worker (OpenEvolve) can evolve:

  - initial_program.py : `combine(preds) -> combined`  (seed = mean; the EVOLVE target)
  - evaluator.py       : loads the component's predictions via the task's loader, applies `combine`,
                         scores via the task's official scorer, returns {combined_score}
                         (negated when lower-is-better, so maximizing always improves the component)

A task opts in by exposing a ComponentSpec (predictions loader + scorer, given as importable refs). The
STRATEGY (ensemble + evolve the combination) lives here and works for ANY task; only the domain
primitives (how to fetch this component's predictions, how to score it) live in the task — the same
interface boundary as score()/surfaces(). The agent DISCOVERS the weak component and instantiates this;
it doesn't get a hand-coded answer.
"""
import os

from core.pipeline import Surface


class ComponentSpec:
    """One objective component the agent can attack by prediction-ensembling.

    name        : component name (matches residual()'s gap name)
    loader_ref  : "module:function" -> callable() -> {model_label: prediction (array-like)}
    scorer_ref  : "module:function" -> callable(combined_prediction) -> float metric
    direction   : "min" (lower better, e.g. κ_SRME/RMSD) or "max" (higher better, e.g. F1)
    """
    def __init__(self, name, loader_ref, scorer_ref, direction="max"):
        self.name = name
        self.loader_ref = loader_ref
        self.scorer_ref = scorer_ref
        self.direction = direction


_SEED = '''"""Ensemble surface for the '{name}' component: combine the frozen models' predictions.
EVOLVED by a worker. Inference-only. Seed = plain mean; evolution may reweight, trim, or robust-combine.
  preds : dict {{model_label: array-like prediction}} for this component.
Return: one combined prediction (same shape as each model's), scored by the component's official metric.
"""
import numpy as np


# EVOLVE-BLOCK-START
def combine(preds):
    stack = np.stack([np.asarray(v, dtype=np.float64) for v in preds.values()], axis=0)
    return stack.mean(axis=0)
# EVOLVE-BLOCK-END
'''

_EVAL = '''"""Auto-generated evaluator for the '{name}' ensemble surface (correct-by-construction).
Scores a candidate combine() by the component's OFFICIAL metric. combined_score is maximized, so a
lower-is-better metric is negated. Any failure scores very low (worse than any real result) — never faked.
"""
import importlib
import importlib.util
import os
import sys

import numpy as np

ROOT = {root!r}
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vendor", "openevolve"))
try:
    from openevolve.evaluation_result import EvaluationResult
except Exception:
    EvaluationResult = None

_FAIL = -1e9        # combined_score for any failure (maximized => failures rank worst)


def _ref(r):
    mod, fn = r.split(":")
    return getattr(importlib.import_module(mod), fn)

LOADER = _ref({loader_ref!r})
SCORER = _ref({scorer_ref!r})
DIRECTION = {direction!r}
_PREDS = LOADER()          # load the component's model predictions ONCE


def evaluate(program_path):
    try:
        spec = importlib.util.spec_from_file_location("cand_combine", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        combined = mod.combine(_PREDS)
    except Exception:
        return {{"combined_score": _FAIL}}
    try:
        metric = float(SCORER(combined))
        if not np.isfinite(metric):
            return {{"combined_score": _FAIL}}
    except Exception:
        return {{"combined_score": _FAIL}}
    score = -metric if DIRECTION == "min" else metric
    art = f"{name} metric = {{metric:.5f}} (direction={{DIRECTION}}); combined_score = {{score:.5f}}"
    if EvaluationResult is not None:
        return EvaluationResult(metrics={{"combined_score": score}}, artifacts={{"{name}": art}})
    return {{"combined_score": score}}
'''


def make_ensemble_surface(spec, out_root, root=None):
    """Materialize a Surface that evolves how to combine `spec`'s model predictions, scored by `spec`'s
    official metric. Correct-by-construction — no LLM guesswork, no per-component hand-coding."""
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stage = f"ens_{spec.name}"
    d = os.path.join(out_root, stage)
    os.makedirs(d, exist_ok=True)
    sp = os.path.join(d, "initial_program.py")
    ev = os.path.join(d, "evaluator.py")
    open(sp, "w").write(_SEED.format(name=spec.name))
    open(ev, "w").write(_EVAL.format(name=spec.name, root=root, loader_ref=spec.loader_ref,
                                     scorer_ref=spec.scorer_ref, direction=spec.direction))
    return Surface(stage, stage, sp, ev)
