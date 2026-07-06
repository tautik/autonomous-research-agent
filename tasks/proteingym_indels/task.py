"""The task interface the (task-agnostic) planner consumes for ProteinGym DMS-Indels.

This is the ONLY task-specific glue: it tells the planner how to validate the evaluator, score a
program on a split, estimate inner-val noise, and open the sealed set once.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SQ = os.path.join(ROOT, "tasks", "proteingym_indels", "surfaces", "squeeze")

from core.pipeline import Surface
from tasks.proteingym_indels import data as D
from tasks.proteingym_indels.metric import load_reference
from tasks.proteingym_indels.pipeline import grouped_score, load_squeeze, published_grouped

REF = load_reference()
_U = dict(zip(REF["DMS_id"], REF["UniProt_ID"]))
_C = dict(zip(REF["DMS_id"], REF["Selection Type"]))


def _read(name):
    return open(os.path.join(ROOT, "splits", f"{name}.txt")).read().split()


class IndelTask:
    name = "proteingym_indels"

    def __init__(self):
        self.MODELS = D.list_models()
        self.splits = {"tune": _read("tune"), "inner_val": _read("inner_val"), "sealed": _read("sealed")}

    def reproduce_baseline(self):
        v = published_grouped("Progen2_medium")
        return {"name": "ProGen2-M", "value": round(v, 4), "known": 0.4647,
                "validated": abs(v - 0.4647) < 0.002}

    def surfaces(self):
        return [Surface("squeeze", "squeeze", os.path.join(SQ, "initial_program.py"),
                        os.path.join(SQ, "evaluator.py"))]

    def seed_program(self):
        return os.path.join(SQ, "initial_program.py")

    def score(self, program, split, detailed=False):
        g, cats, pa = grouped_score(load_squeeze(program), self.splits[split], self.MODELS)
        return (g, cats, pa) if detailed else g

    def cat_lifts(self, cand, champ):
        _, cc, _ = self.score(cand, "tune", detailed=True)
        _, cb, _ = self.score(champ, "tune", detailed=True)
        return {k: cc.get(k, 0.0) - cb.get(k, 0.0) for k in cb}

    def inner_noise(self, nboot=400, seed=0):
        _, _, pa = self.score(self.seed_program(), "inner_val", detailed=True)
        rows = [(_U[a], _C[a], pa[a]) for a in pa]

        def grp(rs):
            df = pd.DataFrame(rs, columns=["u", "c", "v"])
            return float(df.groupby(["u", "c"]).v.mean().groupby(level=1).mean().mean())

        rng = np.random.default_rng(seed)
        bs = [grp([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(nboot)]
        return float(np.std(bs))

    def open_sealed(self, program):
        return self.score(program, "sealed")

    def explore(self, run_dir, budget=2.0, max_steps=10):
        """EXPLORE phase: hand the agent research + empirical-test tools to hunt a signal itself."""
        from tasks.proteingym_indels.explore import run_explore
        return run_explore(run_dir, budget=budget, max_steps=max_steps)
