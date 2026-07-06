"""Generality check: the task-agnostic ORIENT (find + validate evaluator) works on a 2nd domain."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tasks.matbench_discovery.orient import orient
from tasks.matbench_discovery.metric import mae, stability_f1

results = []
def check(n, c, e=""):
    results.append(c); print(f"[{'PASS' if c else 'FAIL'}] {n}  {e}")

o = orient()
check("ORIENT read a 2nd-domain TASK.md", o["task_md_chars"] > 100)
check("ORIENT found + VALIDATED the materials evaluator", o["evaluator"]["validated"] is True)
check("metric MAE correct on known example", abs(mae([-0.1,0.05],[-0.05,0.1]) - 0.05) < 1e-9)
check("metric F1 correct (perfect case = 1.0)", abs(stability_f1([-0.1,0.2],[-0.05,0.3]) - 1.0) < 1e-9)
print(f"\n{sum(results)}/{len(results)} passed"); sys.exit(0 if all(results) else 1)
