"""Layer 5 — deterministic recorder (PRIMARY observability; always-on; NEVER an agent).

Every round decision, worker score, spend tick, stop-check → an append-only, crash-surviving JSONL
state file. This is the cross-round memory: a fresh process can replay it to recover where a run was.
It is plain code, not an LLM's opinion — that's the point (§5: tracking is deterministic).
"""
import json
import os
import time


class Recorder:
    def __init__(self, run_dir):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.path = os.path.join(run_dir, "state.jsonl")

    def record(self, kind, **fields):
        rec = {"ts": time.time(), "kind": kind, **fields}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
        return rec

    def events(self, kind=None):
        if not os.path.exists(self.path):
            return []
        out = []
        for line in open(self.path):
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            if kind is None or e.get("kind") == kind:
                out.append(e)
        return out

    def last(self, kind):
        evs = self.events(kind)
        return evs[-1] if evs else None

    def best_score(self, metric="inner_val"):
        """Highest recorded score of a given basis across the run (None if none)."""
        vals = [e.get("score") for e in self.events("score") if e.get("basis") == metric and e.get("score") is not None]
        return max(vals) if vals else None
