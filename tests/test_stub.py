"""Stub-pipeline gate: the metric machinery reproduces KNOWN published baselines.

This is the honest validation that our evaluator is correct (reproduce-baseline-first). It does NOT
assert our squeeze beats anything — only that the grouped-Spearman pipeline reproduces the published
ProGen2-M (0.4647) and PoET (0.5169) numbers, and that the seed squeeze + pipeline run end-to-end.
Run:  uv run python tests/test_stub.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tasks.proteingym_indels.metric import load_reference
from tasks.proteingym_indels.pipeline import grouped_score, load_squeeze, published_grouped

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


ref = load_reference()
all_assays = sorted(ref["DMS_id"].tolist())

# --- the gate: reproduce published baselines exactly (metric is honest) ---
pg = published_grouped("Progen2_medium")
poet = published_grouped("PoET")
check("metric reproduces published ProGen2-M (0.4647)", abs(pg - 0.4647) < 0.002, f"got {pg:.4f}")
check("metric reproduces published PoET (0.5169)", abs(poet - 0.5169) < 0.002, f"got {poet:.4f}")

# --- the seed squeeze runs end-to-end and is finite / sane ---
squeeze = load_squeeze(os.path.join(ROOT, "tasks", "proteingym_indels", "surfaces", "squeeze",
                                    "initial_program.py"))
g, cats, pa = grouped_score(squeeze, all_assays, ["medium"])
check("seed squeeze produces a finite grouped score on full-66", 0.0 < g < 1.0, f"got {g:.4f}")
check("seed squeeze scored all 66 assays", len(pa) == 66, f"n={len(pa)}")
check("seed squeeze (no-length-norm) >= published medium (LESSONS §4)", g >= pg - 0.002,
      f"seed {g:.4f} vs published {pg:.4f}")
check("all 4 categories represented in per-category", len(cats) == 4, f"cats={list(cats)}")

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
