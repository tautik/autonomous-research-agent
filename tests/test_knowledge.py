"""Test the semantic KNOWLEDGE-STATE (MAT): update-in-place, dedup, persist, render.
Run: uv run python tests/test_knowledge.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.knowledge import Knowledge, seed_matbench_knowledge

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


TDIR = os.path.join(ROOT, "runs", "_knowledge_test")
import shutil
if os.path.exists(TDIR):
    shutil.rmtree(TDIR)
k = Knowledge("toytask", dir=TDIR)

check("blank state before anything is written", k.render().startswith("(no prior knowledge"))

k.set_metric("score = a + b", constants={"w": 1.0}, validated_against="known=2.0")
k.set_component("a", weight=0.5, target=1.0, best=0.9, how_measured="direct")
k.set_component("a", best=0.95)   # UPDATE in place, not append
s = k.load()
check("component updates in place (dedup by name)", s["components"]["a"]["best"] == 0.95
      and s["components"]["a"]["target"] == 1.0 and len(s["components"]) == 1)

k.add_ruled_out("approach X"); k.add_ruled_out("approach X")   # dedup
check("ruled_out dedups", k.load()["ruled_out"] == ["approach X"])

k.set_best_result(0.99, beats_target=True, verified=True)
check("persists across new handle (reload)", Knowledge("toytask", dir=TDIR).load()["best_result"]["value"] == 0.99)

r = k.render()
check("render shows metric + component + ruled-out", "score = a + b" in r and "component a" in r and "ruled out" in r)

# seed the REAL matbench knowledge and sanity-check the key facts
km = seed_matbench_knowledge()
sm = km.load()
check("matbench: correct RMSD_BASELINE=0.15 recorded (not a guess)", sm["metric"]["constants"]["RMSD_BASELINE"] == 0.15)
check("matbench: #1 marked ILLEGAL as a building block", sm["building_blocks"]["EqFlashV2"]["legal"] is False)
check("matbench: best result is ARTIFACT-backed (provenance), not chat-typed",
      "artifacts" in (sm["best_result"].get("provenance") or "") and sm["best_result"]["beats_target"],
      f"-> {sm['best_result'].get('value')} src={sm['best_result'].get('provenance')}")
check("matbench: unmeasured RMSD honestly flagged UNVERIFIED (no artifact)",
      sm["components"]["RMSD"].get("provenance") is None)

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
