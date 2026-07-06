"""Test the procedural SKILL LIBRARY: add, persist (dedup last-write-wins), retrieve by relevance, render.
Run: uv run python tests/test_skills.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.skills import SkillLibrary, seed_default_skills

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


PATH = os.path.join(ROOT, "runs", "_skills_test.jsonl")
if os.path.exists(PATH):
    os.remove(PATH)
lib = SkillLibrary(PATH)

# add + retrieve
lib.add("ensemble_component_predictions", "combine models' predictions for a component", "code...",
        tags=["ensemble", "combine"], when_to_use="weak component", verified=True)
lib.add("onboard_package_data", "install a package and run its loader for data", "code...",
        tags=["data", "download"], when_to_use="package-based data", verified=True)
check("added skills persist + reload", len(lib.all()) == 2)

hits = lib.search("how do I combine several models predictions", k=3)
check("search retrieves the relevant skill first", hits and hits[0]["name"] == "ensemble_component_predictions",
      f"-> {[h['name'] for h in hits]}")

hits2 = lib.search("get the dataset via a pip package", k=3)
check("search retrieves the data-onboarding skill", hits2 and hits2[0]["name"] == "onboard_package_data",
      f"-> {[h['name'] for h in hits2]}")

# dedup: update a skill by name -> last write wins, count unchanged
lib.add("onboard_package_data", "UPDATED desc", "new code", verified=True)
check("update dedups by name (last write wins)", len(lib.all()) == 2
      and lib.get("onboard_package_data")["description"] == "UPDATED desc")

# render = agent-readable catalog
cat = lib.render("combine predictions", k=3)
check("render produces a readable catalog with [verified] tags", "ensemble_component_predictions" in cat and "[verified]" in cat)

# seed the REAL library (the proven levers) into the default location
os.remove(PATH)
real = seed_default_skills()
names = {s["name"] for s in real.all()}
check("seeded the proven levers into the default library",
      {"validate_scorer_against_known", "ensemble_component_predictions", "onboard_package_data",
       "pick_strong_building_blocks", "reproduce_baseline_first"} <= names, str(sorted(names)))

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
