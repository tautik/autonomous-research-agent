"""Layer 2 — SURFACES + the PIPELINE-COMPOSITION CONTRACT.

A SURFACE is a self-contained (initial_program, evaluator, config) improving ONE STAGE of an explicit
pipeline: preprocess -> signal -> squeeze -> score. Surfaces are pipeline STAGES, NOT a mergeable
monolith and NOT an LLM merging code.

"Synthesize" = update the changed stage's program and RE-RUN the pipeline INCREMENTALLY with CACHED
stage outputs: recompute ONLY the changed stage (and everything downstream of it, whose input changed),
reuse cached outputs of unchanged upstream stages — especially the expensive GPU/MSA stages. This file
is that contract, in code, before the planner uses it.
"""
import hashlib
import json
from dataclasses import dataclass


@dataclass
class Surface:
    name: str            # e.g. "squeeze"
    stage: str           # which pipeline stage it improves
    initial_program: str # path to the program with EVOLVE-BLOCK markers
    evaluator: str       # path to the OpenEvolve evaluator for this stage


def _key(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


class StageCache:
    """Caches each stage's output keyed by its inputs. exec_count tracks what actually (re)ran."""

    def __init__(self):
        self.store = {}        # stage -> {"key": ..., "val": ...}
        self.exec_count = {}   # stage -> times actually computed

    def get_or_compute(self, stage, key, compute):
        cached = self.store.get(stage)
        if cached is not None and cached["key"] == key:
            return cached["val"]            # cache hit — stage NOT recomputed
        val = compute()
        self.exec_count[stage] = self.exec_count.get(stage, 0) + 1
        self.store[stage] = {"key": key, "val": val}
        return val


class Pipeline:
    """stages = [(name, key_fn(ctx, prev_output)->hashable, compute(prev_output, ctx)->output), ...].

    A stage's key encodes its inputs + program version. Change one stage's program -> only its key
    changes -> only it recomputes; its new output changes downstream keys -> downstream recomputes;
    upstream keys are unchanged -> upstream is served from cache. That IS the incremental contract.
    """

    def __init__(self, stages, cache=None):
        self.stages = stages
        self.cache = cache or StageCache()

    def run(self, ctx):
        prev = None
        for name, key_fn, compute in self.stages:
            key = _key([name, key_fn(ctx, prev)])
            prev = self.cache.get_or_compute(name, key, (lambda p=prev: compute(p, ctx)))
        return prev
