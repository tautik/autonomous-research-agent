"""ORIENT-only generality check on a 2nd domain: read TASK.md, find + validate the evaluator.

This is the FAST, OFFLINE generality probe (no data download): it confirms the task-agnostic ORIENT
shape works outside proteins by sanity-checking the metric on a small hand-checkable example. The
REAL ORIENT gate the Planner runs (reproduce TACE's published F1 from raw WBM preds) lives in
task.MatBenchDiscoveryTask.reproduce_baseline() — that one downloads data; this one does not.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tasks.matbench_discovery.metric import mae, stability_f1
from tasks.matbench_discovery.task import MatBenchDiscoveryTask

# hand-checkable example (by hand: MAE=0.07, stability-F1=0.8) — the offline evaluator-validation path.
_E_TRUE = [-0.10, 0.05, -0.20, 0.30, 0.00]
_E_PRED = [-0.05, 0.10, -0.15, 0.20, 0.10]
_KNOWN_MAE, _KNOWN_F1 = 0.07, 0.8


def orient():
    t = MatBenchDiscoveryTask()
    md = t.task_md()
    m, f = mae(_E_TRUE, _E_PRED), stability_f1(_E_TRUE, _E_PRED)
    validated = abs(m - _KNOWN_MAE) < 1e-6 and abs(f - _KNOWN_F1) < 1e-6
    return {"task": t.name, "task_md_chars": len(md),
            "evaluator": {"name": "MatBench-Discovery metric (MAE+F1) on a hand-checkable example",
                          "value": {"mae": round(m, 4), "f1": round(f, 4)},
                          "known": {"mae": _KNOWN_MAE, "f1": _KNOWN_F1}, "validated": validated,
                          "method": "offline sanity-check; real ORIENT gate reproduces TACE F1 (see task.py)"}}


if __name__ == "__main__":
    import json
    print(json.dumps(orient(), indent=2))
