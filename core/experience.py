"""Cross-run EXPERIENCE store — the agent's long-term memory ACROSS runs (not per-run).

The point (see the hardcoding mistake it replaces): findings must NOT be pasted into source constants.
Instead every run APPENDS what it did — discoveries, measured results, failures, the champion — to one
project-level append-only JSONL, and the next run READS it at startup to resume from accumulated
knowledge. That is what lets run N build on runs 1..N-1 (run 4 sees runs 1-2-3) instead of starting cold
or being hand-fed answers.

Record kinds:
  - "measured"  : a real number produced by a run   -> {name, value, ...evidence}
  - "discovery" : something the agent reasoned/found -> {what, ...}
  - "failure"   : something that was tried and failed-> {what, why}
  - "run"       : a run summary                      -> {status, champion, ...}
"""
import json
import os
import time

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "runs", "experience.jsonl")


class Experience:
    def __init__(self, path=DEFAULT_PATH, task=None):
        self.path = path
        self.task = task
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def append(self, run_id, kind, **fields):
        rec = {"ts": time.time(), "run_id": run_id, "task": self.task, "kind": kind, **fields}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
        return rec

    # convenience recorders
    def measured(self, run_id, name, value, **evidence):
        return self.append(run_id, "measured", name=name, value=value, **evidence)

    def discovery(self, run_id, what, **fields):
        return self.append(run_id, "discovery", what=what, **fields)

    def failure(self, run_id, what, why=""):
        return self.append(run_id, "failure", what=what, why=why)

    def records(self, kind=None):
        if not os.path.exists(self.path):
            return []
        out = []
        for line in open(self.path):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if self.task is not None and r.get("task") not in (None, self.task):
                continue
            if kind and r.get("kind") != kind:
                continue
            out.append(r)
        return out

    def latest(self, name):
        """Latest measured value for a named finding (or None if never measured)."""
        hit = None
        for r in self.records(kind="measured"):
            if r.get("name") == name:
                hit = r
        return hit

    def summary(self):
        """What a new run should know: how many prior runs, and the latest measured value per finding."""
        runs = []
        for r in self.records():
            rid = r.get("run_id")
            if rid and rid not in runs:
                runs.append(rid)
        measured = {}
        for r in self.records(kind="measured"):
            if r.get("name"):
                measured[r["name"]] = r.get("value")
        failures = [r.get("what") for r in self.records(kind="failure")]
        return {"prior_runs": len(runs), "run_ids": runs, "measured": measured, "failures": failures}
