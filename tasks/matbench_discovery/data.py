"""MatBench Discovery data access — load WBM ground truth + frozen models' predictions (Figshare,
cached locally by the matbench-discovery package) and partition Unique Prototypes into disjoint
TUNE / INNER_VAL / SEALED material-id splits.

Splits are a DETERMINISTIC hash partition of the Unique-Prototype material-ids (no leakage: a structure
is in exactly one split). TUNE steers the search (evaluator reads only this); INNER_VAL is the overfit
guard; SEALED is opened ONCE on the champion. This mirrors the proteingym split discipline, moved from
per-assay grouping to per-structure hashing since WBM has one flat structure population.

The full WBM Unique-Prototype set is ~215k structures. To keep the FREE, no-GPU F1-lever loop fast, we
sample a fixed subset (SUBSET_N, seeded) for the split population; set MBD_FULL=1 to use all rows for a
final headline run. Either way the scorer is the OFFICIAL one, so numbers are leaderboard-comparable.
"""
import functools
import hashlib
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# fractions of the Unique-Prototype population going to each split (disjoint, sum to 1).
SPLIT_FRACTIONS = {"tune": 0.5, "inner_val": 0.25, "sealed": 0.25}
SUBSET_N = int(os.environ.get("MBD_SUBSET_N", "40000"))   # sampled pop for the fast F1 loop
_FULL = os.environ.get("MBD_FULL", "") not in ("", "0", "false")

from tasks.matbench_discovery.pipeline import RUNNABLE      # noqa: E402


def _split_of(mat_id):
    """Deterministic split assignment for a material-id (stable across processes/machines)."""
    h = int(hashlib.sha1(str(mat_id).encode()).hexdigest(), 16) % 1000 / 1000.0
    lo = 0.0
    for name, frac in SPLIT_FRACTIONS.items():
        if h < lo + frac:
            return name
        lo += frac
    return "sealed"


@functools.lru_cache(maxsize=1)
def _load_full():
    """Load WBM + runnable models' preds on Unique Prototypes ONCE (cached download). Returns
    (df, each_true) restricted to rows where all runnable models have predictions."""
    from matbench_discovery.data import load_df_wbm_with_preds
    from matbench_discovery.enums import MbdKey, TestSubset

    df = load_df_wbm_with_preds(models=list(RUNNABLE), subset=TestSubset.uniq_protos, pbar=False)
    # keep only rows where every runnable model has a prediction (fair, aligned ensembling)
    have = [m for m in RUNNABLE if m in df.columns]
    df = df.dropna(subset=have + ["e_form_per_atom_mp2020_corrected", MbdKey.each_true])
    if not _FULL and len(df) > SUBSET_N:
        df = df.sample(n=SUBSET_N, random_state=0)
    each_true = df[MbdKey.each_true]
    return df, each_true


@functools.lru_cache(maxsize=8)
def load_wbm_slice(split):
    """Return (df, each_true) for one split (tune/inner_val/sealed), or the whole population if
    split=='all'. Slicing is by the deterministic per-material-id hash partition."""
    df, each_true = _load_full()
    if split == "all":
        return df, each_true
    keep = df.index.to_series().map(_split_of) == split
    d = df[keep.values]
    return d, d[each_true.name]


def split_sizes():
    df, _ = _load_full()
    s = df.index.to_series().map(_split_of)
    return {k: int((s == k).sum()) for k in SPLIT_FRACTIONS} | {"total": len(df)}
