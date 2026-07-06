"""Layer 2 test: the incremental contract — change one stage, only it (and downstream) recompute.

Uses toy stages with counters (no bags needed). Run: uv run python tests/test_pipeline.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.pipeline import Pipeline, StageCache, Surface

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


# pipeline: preprocess (expensive, depends only on data) -> squeeze (cheap, depends on its program)
#           -> score (depends on squeeze output)
def make(cache):
    stages = [
        ("preprocess",
         lambda ctx, prev: ctx["data_version"],                       # depends only on data
         lambda prev, ctx: {"bags": ctx["data_version"]}),
        ("squeeze",
         lambda ctx, prev: (prev, ctx["squeeze_program"]),            # depends on upstream + its program
         lambda prev, ctx: {"scores": f"{prev['bags']}:{ctx['squeeze_program']}"}),
        ("score",
         lambda ctx, prev: prev,                                      # depends on squeeze output
         lambda prev, ctx: {"grouped": hash(prev["scores"]) % 1000}),
    ]
    return Pipeline(stages, cache=cache)


cache = StageCache()
ctx = {"data_version": "v1", "squeeze_program": "seed"}
make(cache).run(ctx)
check("first run computes all 3 stages", cache.exec_count == {"preprocess": 1, "squeeze": 1, "score": 1},
      str(cache.exec_count))

# change ONLY the squeeze program -> preprocess must be a cache hit; squeeze + score recompute
ctx2 = {"data_version": "v1", "squeeze_program": "evolved_1"}
make(cache).run(ctx2)
check("changing squeeze does NOT recompute preprocess (cache hit)", cache.exec_count["preprocess"] == 1,
      f"preprocess ran {cache.exec_count['preprocess']}x")
check("changing squeeze recomputes squeeze", cache.exec_count["squeeze"] == 2)
check("changing squeeze recomputes downstream score", cache.exec_count["score"] == 2)

# re-run identical ctx -> everything is a cache hit (no recompute)
make(cache).run(ctx2)
check("identical re-run recomputes nothing", cache.exec_count == {"preprocess": 1, "squeeze": 2, "score": 2},
      str(cache.exec_count))

# changing the expensive upstream stage cascades to everything
ctx3 = {"data_version": "v2", "squeeze_program": "evolved_1"}
make(cache).run(ctx3)
check("changing preprocess cascades downstream",
      cache.exec_count == {"preprocess": 2, "squeeze": 3, "score": 3}, str(cache.exec_count))

# Surface dataclass sanity
s = Surface(name="squeeze", stage="squeeze", initial_program="ip.py", evaluator="ev.py")
check("Surface holds a stage spec", s.stage == "squeeze" and s.name == "squeeze")

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
