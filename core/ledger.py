"""Layer 5b — append-only IDEA LEDGER. Kills the "we assumed it was done" mistake.

Every idea is tagged [MEASURED] (run, with a real number + log ref), [PREDICTED] (reasoned, not run),
or [NOT-DONE] (deferred). NOTHING is "done" without [MEASURED]. Append-only on disk.
"""
import json
import os
import time

TAGS = {"MEASURED", "PREDICTED", "NOT-DONE"}


class Ledger:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def add(self, idea, tag, **evidence):
        if tag not in TAGS:
            raise ValueError(f"tag must be one of {TAGS}, got {tag}")
        if tag == "MEASURED" and "value" not in evidence:
            raise ValueError("a MEASURED entry needs a real 'value' (no number => not measured)")
        rec = {"ts": time.time(), "idea": idea, "tag": tag, **evidence}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
        return rec

    def entries(self, tag=None):
        if not os.path.exists(self.path):
            return []
        out = []
        for line in open(self.path):
            line = line.strip()
            if line:
                try:
                    e = json.loads(line)
                    if tag is None or e.get("tag") == tag:
                        out.append(e)
                except Exception:
                    pass
        return out
