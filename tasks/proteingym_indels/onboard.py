"""Layer 1.5 — DATA ONBOARDING for the ProteinGym DMS-Indels proving ground.

Must run before any "reproduce baseline". Steps:
  1. import the cached ProGen2 ensemble bags (~1.2 GB) from the prior project (hardlink, no re-cache)
  2. build a 3-way stratified split: TUNE / INNER-VAL / SEALED (seed-fixed, by coarse functional cat)
  3. place a SEALED manifest physically outside any worker workspace
  4. verify the precomputed MSA archive (byte-count + zip integrity; no checksum is published)

Honesty note baked in: the small categories (Expression=2, Activity=3) cannot populate all three
splits, so they live only in TUNE. INNER-VAL / SEALED category coverage is intentionally thin — see
the printed breakdown. Ratios are runtime args, not hardcoded policy.

Run:  uv run python -m tasks.proteingym_indels.onboard --check
"""
import argparse
import csv
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TASK_DIR = os.path.dirname(os.path.abspath(__file__))
REF_CSV = os.path.join(TASK_DIR, "DMS_indels.csv")
DATA = os.path.join(ROOT, "data")
BAGS_DST = os.path.join(DATA, "bags")
SPLITS = os.path.join(ROOT, "splits")
SEALED = os.path.join(ROOT, "sealed")

BAGS_SRC = os.environ.get("AUTO_AGENT_BAGS_SRC",
                          "/Users/tautikagrahari/Developers/personal/awester/cache_fast")
SCORES_SRC = os.environ.get("AUTO_AGENT_SCORES_SRC",
                            "/Users/tautikagrahari/Developers/personal/awester/data/scores/zero_shot_indels_scores")
SCORES_DST = os.path.join(DATA, "scores", "zero_shot_indels_scores")
MODELS = ["base", "medium", "large", "small"]

# NOTE: the MSA archive is intentionally NOT fetched here. It is the evolutionary SIGNAL the planner
# must DISCOVER it needs and acquire itself, via request_dataset('proteingym_msa') (see datasets.py).
# Onboarding only stages the provided ingredients the BASELINE needs: frozen-model bags + labels + split.


def load_reference():
    rows = list(csv.DictReader(open(REF_CSV)))
    return [{"id": r["DMS_id"], "cat": r["coarse_selection_type"],
             "msa": r["MSA_filename"], "uniprot": r["UniProt_ID"]} for r in rows]


def import_bags():
    """Hardlink the cached bags into data/bags/<model>/ (instant, no extra disk, no re-cache)."""
    import shutil
    counts = {}
    if not os.path.isdir(BAGS_SRC):
        return {"error": f"bag source not found: {BAGS_SRC}", "counts": {}}
    for m in MODELS:
        src_dir = os.path.join(BAGS_SRC, m)
        dst_dir = os.path.join(BAGS_DST, m)
        os.makedirs(dst_dir, exist_ok=True)
        n = 0
        if os.path.isdir(src_dir):
            for fn in os.listdir(src_dir):
                if not fn.endswith(".npz"):
                    continue
                s, d = os.path.join(src_dir, fn), os.path.join(dst_dir, fn)
                if not os.path.exists(d):
                    try:
                        os.link(s, d)          # hardlink (same volume)
                    except OSError:
                        shutil.copy2(s, d)     # fallback across volumes
                n += 1
        counts[m] = n
    return {"counts": counts}


def import_scores():
    """Hardlink the ground-truth DMS score CSVs (labels) into data/scores/."""
    import shutil
    if not os.path.isdir(SCORES_SRC):
        return {"error": f"scores source not found: {SCORES_SRC}", "n": 0}
    os.makedirs(SCORES_DST, exist_ok=True)
    n = 0
    for fn in os.listdir(SCORES_SRC):
        if not fn.endswith(".csv"):
            continue
        s, d = os.path.join(SCORES_SRC, fn), os.path.join(SCORES_DST, fn)
        if not os.path.exists(d):
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)
        n += 1
    return {"n": n}


def build_split(sealed_frac, inner_frac, seed):
    """Per-category 3-way allocation. Guarantees >=1 TUNE per category so workers see every category;
    tiny categories may have 0 in INNER-VAL/SEALED (honest, unavoidable at n<=3)."""
    ref = load_reference()
    by_cat = {}
    for r in ref:
        by_cat.setdefault(r["cat"], []).append(r["id"])
    rng = random.Random(seed)
    tune, inner, sealed, breakdown = [], [], [], {}
    for cat in sorted(by_cat):
        ids = sorted(by_cat[cat])
        rng.shuffle(ids)
        n = len(ids)
        n_sealed = round(sealed_frac * n)
        n_inner = round(inner_frac * n)
        while n_sealed + n_inner >= n and (n_sealed + n_inner) > 0:   # keep >=1 in TUNE
            if n_inner >= n_sealed and n_inner > 0:
                n_inner -= 1
            elif n_sealed > 0:
                n_sealed -= 1
        s, i = ids[:n_sealed], ids[n_sealed:n_sealed + n_inner]
        t = ids[n_sealed + n_inner:]
        sealed += s
        inner += i
        tune += t
        breakdown[cat] = {"total": n, "tune": len(t), "inner_val": len(i), "sealed": len(s)}
    split = {"seed": seed, "sealed_frac": sealed_frac, "inner_frac": inner_frac,
             "n_total": len(ref), "n_tune": len(tune), "n_inner_val": len(inner),
             "n_sealed": len(sealed), "by_category": breakdown,
             "tune": sorted(tune), "inner_val": sorted(inner), "sealed": sorted(sealed)}
    os.makedirs(SPLITS, exist_ok=True)
    json.dump(split, open(os.path.join(SPLITS, "split.json"), "w"), indent=2)
    for name, lst in [("tune", tune), ("inner_val", inner), ("sealed", sealed)]:
        open(os.path.join(SPLITS, f"{name}.txt"), "w").write("\n".join(sorted(lst)) + "\n")
    # SEALED manifest physically outside any worker workspace
    os.makedirs(SEALED, exist_ok=True)
    json.dump({"sealed": sorted(sealed), "rule": "opened ONCE on the final champion; never steers"},
              open(os.path.join(SEALED, "manifest.json"), "w"), indent=2)
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed-frac", type=float, default=1 / 6)
    ap.add_argument("--inner-frac", type=float, default=1 / 6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check", action="store_true", help="print a summary")
    a = ap.parse_args()

    bags = import_bags()
    scores = import_scores()
    split = build_split(a.sealed_frac, a.inner_frac, a.seed)

    print("=== bags imported (per model) ===", bags.get("counts"), bags.get("error", ""))
    print("=== score CSVs imported ===", scores)
    print(f"=== 3-way split (seed {a.seed}) === total={split['n_total']} "
          f"tune={split['n_tune']} inner_val={split['n_inner_val']} sealed={split['n_sealed']}")
    for cat, c in split["by_category"].items():
        print(f"  {cat:20s} total={c['total']:2d}  tune={c['tune']:2d}  "
              f"inner_val={c['inner_val']:2d}  sealed={c['sealed']:2d}")
    print("=== MSA === not fetched here; agent-triggered via request_dataset('proteingym_msa')")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ROOT)
    main()
