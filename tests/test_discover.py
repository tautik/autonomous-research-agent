"""Cheap unit test for the DISCOVER-WHAT'S-LEFT navigation step (no worker, no GPU).

Proves the general mechanism: given a composite objective whose first sub-score is already ahead of
target but a SECOND component is still behind, the planner decomposes it, identifies the binding
component, and navigates DECIDE to the surface that addresses it. Tasks without residual() fall
through unchanged.
Run:  uv run python tests/test_discover.py
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.pipeline import Surface
from core.planner import Planner

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


def surf(stage):
    return Surface(stage, stage, __file__, __file__)   # paths unused by discover/decide


class CompositeMock:
    """A task with a 2-component composite: 'f1' already ahead (gap<=0), 'kappa' still behind (gap>0)."""
    name = "composite_mock"

    def inner_noise(self):
        return 0.01

    def surfaces(self):
        return [surf("ensemble"), surf("kappa")]

    def residual(self, champion):
        return [
            {"name": "f1", "achieved": 0.9347, "target": 0.929, "gap": -0.0057, "surface": "ensemble"},
            {"name": "kappa_srme", "achieved": 0.101, "target": 0.094, "gap": 0.007, "surface": "kappa"},
        ]


class NoResidualMock(CompositeMock):
    residual = property(lambda self: (_ for _ in ()).throw(AttributeError))  # hasattr(...) -> False


run_dir = os.path.join(ROOT, "runs", "_discover_test")
if os.path.exists(run_dir):
    shutil.rmtree(run_dir)
EXP = os.path.join(ROOT, "runs", "_discover_exp.jsonl")   # temp cross-run store (don't touch the real one)
if os.path.exists(EXP):
    os.remove(EXP)

# --- composite task: must discover kappa is binding and navigate there ---
p = Planner(CompositeMock(), run_dir, max_rounds=1, experience_path=EXP)
surfaces = p.task.surfaces()
binding = p.discover("champ", surfaces)
check("discovered the binding component is the kappa surface", binding == "kappa", f"-> {binding}")

chosen = p.decide(surfaces, [0.9], prefer=binding)
check("DECIDE navigated to the kappa surface (not the maxed ensemble)", chosen.stage == "kappa",
      f"-> {chosen.stage}")

rec = p.rec.last("discover")
check("discovery is recorded with the gap decomposition", rec is not None and rec.get("binding") == "kappa_srme",
      str(rec.get("gaps") if rec else None))

# --- a task with all gaps closed: nothing addressable, fall through to default ---
class ClosedMock(CompositeMock):
    def residual(self, champion):
        return [{"name": "f1", "achieved": 0.95, "target": 0.929, "gap": -0.02, "surface": "ensemble"},
                {"name": "kappa_srme", "achieved": 0.09, "target": 0.094, "gap": -0.004, "surface": "kappa"}]

p2 = Planner(ClosedMock(), os.path.join(ROOT, "runs", "_discover_test2"), max_rounds=1, experience_path=EXP)
b2 = p2.discover("champ", p2.task.surfaces())
check("no binding gap when everything is ahead of target (returns None)", b2 is None, f"-> {b2}")
chosen2 = p2.decide(p2.task.surfaces(), [0.9], prefer=b2)
check("with no binding gap DECIDE falls through to default surface[0]", chosen2.stage == "ensemble",
      f"-> {chosen2.stage}")

# --- a task WITHOUT residual(): mechanism is inert (backwards compatible) ---
p3 = Planner(NoResidualMock(), os.path.join(ROOT, "runs", "_discover_test3"), max_rounds=1, experience_path=EXP)
b3 = p3.discover("champ", p3.task.surfaces())
check("task without residual() -> discover is a no-op (None)", b3 is None, f"-> {b3}")

# --- SELF-AUTHOR: an unaddressed gap (surface=None) -> the agent invents a lever ---
class UnaddressedMock(CompositeMock):
    def residual(self, champion):
        return [{"name": "f1", "achieved": 0.95, "target": 0.929, "gap": -0.02, "surface": "ensemble"},
                {"name": "rmsd", "achieved": 0.025, "target": 0.021, "gap": 0.004, "surface": None}]

VALID_SEED = "# EVOLVE-BLOCK-START\ndef f(x):\n    return x\n# EVOLVE-BLOCK-END\n"
VALID_EVAL = "def evaluate(program_path):\n    return {'combined_score': 0.0}\n"


def good_author(gap, task, out_root):
    from core.pipeline import Surface
    d = os.path.join(out_root, f"auto_{gap['name']}"); os.makedirs(d, exist_ok=True)
    sp, ev = os.path.join(d, "s.py"), os.path.join(d, "e.py")
    open(sp, "w").write(VALID_SEED); open(ev, "w").write(VALID_EVAL)
    return Surface(f"auto_{gap['name']}", f"auto_{gap['name']}", sp, ev)


p4 = Planner(UnaddressedMock(), os.path.join(ROOT, "runs", "_discover_test4"), max_rounds=1,
             surface_author=good_author, experience_path=EXP)
b4 = p4.discover("champ", p4.task.surfaces())
check("unaddressed binding gap -> agent AUTHORED a new lever", b4 == "auto_rmsd", f"-> {b4}")
check("authored surface is registered on the planner", len(p4._authored) == 1
      and p4._authored[0].stage == "auto_rmsd")
check("author event recorded as 'authored'", (p4.rec.last("author") or {}).get("status") == "authored")

# a broken author (returns None) -> honest reject, nothing registered
p5 = Planner(UnaddressedMock(), os.path.join(ROOT, "runs", "_discover_test5"), max_rounds=1,
             surface_author=lambda g, t, o: None, experience_path=EXP)
b5 = p5.discover("champ", p5.task.surfaces())
check("author that fails the gate -> None, nothing registered", b5 is None and not p5._authored,
      f"-> {b5}")

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
