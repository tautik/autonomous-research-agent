"""MSA access + indel-aware scoring for Spike A (the SIGNAL).

Parses each assay's .a2m (from the precomputed archive), builds a per-match-column amino-acid profile
and conservation, then scores a length-changing mutant by aligning it to the wild-type: matched
columns score by the profile, DELETED columns are penalized by their conservation (deleting a
conserved position is bad), insertions get a flat penalty. This is the TranceptEVE-style "re-align
then score" approach to the open indel-vs-alignment problem.
"""
import csv
import functools
import os
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ZIP = os.path.join(ROOT, "data", "DMS_msa_files.zip")
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}

_REF = {r["DMS_id"]: r for r in csv.DictReader(open(os.path.join(os.path.dirname(__file__), "DMS_indels.csv")))}


@functools.lru_cache(maxsize=1)
def _zip():
    return zipfile.ZipFile(ZIP)


def _read_a2m(msa_filename):
    entry = next(n for n in _zip().namelist() if n.endswith(msa_filename))
    seqs, cur = [], []
    for line in _zip().read(entry).decode().splitlines():
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
                cur = []
        else:
            cur.append(line.strip())
    if cur:
        seqs.append("".join(cur))
    return seqs


@functools.lru_cache(maxsize=128)
def profile(assay):
    """Per-match-column AA profile + conservation, PLUS the full wild-type and a map from each WT
    residue to its match column (or -1 for insert-region residues, which have no profile column).

    a2m: in the focus (first) sequence, UPPERCASE = match column + WT residue, '-' = match-column gap,
    lowercase = insert column + WT residue, '.' = insert gap. Match columns are uppercase/'-'.
    """
    seqs = _read_a2m(_REF[assay]["MSA_filename"])
    focus = seqs[0]
    match_cols = [i for i, ch in enumerate(focus) if ch.isupper() or ch == "-"]
    L = len(match_cols)
    counts = np.full((L, 20), 0.5)  # Laplace pseudocount
    gaps = np.zeros(L)
    tot = np.zeros(L)
    for s in seqs:
        if len(s) != len(focus):
            continue
        for j, col in enumerate(match_cols):
            ch = s[col]
            tot[j] += 1
            if ch == "-":
                gaps[j] += 1
            elif ch in AA_IDX:
                counts[j, AA_IDX[ch]] += 1
    freq = counts / counts.sum(1, keepdims=True)
    logfreq = np.log(freq)
    ent = -(freq * np.log(freq)).sum(1) / np.log(20)
    cons = 1.0 - ent                                   # 1 = fully conserved, 0 = uniform
    gap_freq = gaps / np.maximum(tot, 1.0)             # how often this column is DELETED in nature
    bg = counts.sum(0) / counts.sum()                  # background AA frequency
    log_odds = logfreq - np.log(bg)[None, :]           # match-state log-odds vs background

    # full WT + per-residue match-column index (-1 = insert region)
    wt_chars, col_of, mc = [], [], 0
    for ch in focus:
        if ch == "-":               # match gap (no WT residue) advances match column
            mc += 1
        elif ch == ".":             # insert gap: nothing
            continue
        elif ch.isupper():          # match column + WT residue
            wt_chars.append(ch)
            col_of.append(mc)
            mc += 1
        else:                       # lowercase: WT residue in an insert region (no profile column)
            wt_chars.append(ch.upper())
            col_of.append(-1)
    return {"freq": freq, "logfreq": logfreq, "cons": cons, "L": L, "gap_freq": gap_freq,
            "log_odds": log_odds, "bg": bg, "wt": "".join(wt_chars), "col_of": col_of}


def align_indel(wt, mut):
    """Locate a (mostly) contiguous indel by prefix/suffix matching. Returns
    (matched_wt_cols, deleted_wt_cols, n_inserted). Falls back to None if it can't explain the diff."""
    p = 0
    while p < len(wt) and p < len(mut) and wt[p] == mut[p]:
        p += 1
    s = 0
    while s < len(wt) - p and s < len(mut) - p and wt[-1 - s] == mut[-1 - s]:
        s += 1
    del_cols = list(range(p, len(wt) - s))
    n_ins = len(mut) - p - s
    if n_ins < 0:
        return None
    # implausible if the unmatched middle is a large fraction (likely multi-indel/substitution case)
    if (len(del_cols) + n_ins) > 0.5 * len(wt):
        return None
    matched = list(range(0, p)) + list(range(len(wt) - s, len(wt)))
    return matched, del_cols, n_ins


def score_mutant(mut, prof, del_w=1.0, ins_w=0.5, use_cons_del=True):
    """Higher = fitter. Align mutant to the full WT; matched residues in MATCH columns score by the
    profile; deleted match columns are penalized (by conservation if use_cons_del); deleted insert
    residues + insertions get a small flat penalty."""
    wt, col_of, lf, cons = prof["wt"], prof["col_of"], prof["logfreq"], prof["cons"]
    al = align_indel(wt, mut)
    if al is None:
        return np.nan
    matched, del_pos, n_ins = al
    score = 0.0
    for i in matched:
        c = col_of[i]
        aa = wt[i]
        if c >= 0 and aa in AA_IDX:
            score += lf[c, AA_IDX[aa]]
    for i in del_pos:
        c = col_of[i]
        if c >= 0:
            score -= del_w * (cons[c] if use_cons_del else 1.0)
        else:
            score -= 0.1 * del_w        # deleting a variable insert-region residue: small penalty
    score -= ins_w * n_ins
    return score
