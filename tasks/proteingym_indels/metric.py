"""Official ProteinGym indel grouped-Spearman (the honest judge).

per-assay Spearman -> mean within (UniProt_ID, functional category)
  -> mean across UniProts within each category -> mean across categories.
This is the headline "Average Spearman", NOT a flat mean over assays. Categories are weighted
EQUALLY, so raising the weakest category helps the score most.
"""
import os

import pandas as pd

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
REF_CSV = os.path.join(TASK_DIR, "DMS_indels.csv")


def load_reference():
    """DataFrame[DMS_id, UniProt_ID, 'Selection Type'] for the 66 indel assays."""
    ref = pd.read_csv(REF_CSV)[["DMS_id", "UniProt_ID", "coarse_selection_type"]].copy()
    return ref.rename(columns={"coarse_selection_type": "Selection Type"})


def grouped_average(per_assay: dict, ref: pd.DataFrame) -> float:
    """per_assay: {DMS_id: spearman}. Assays absent from per_assay are dropped, so the score is
    grouped over exactly the assays supplied (e.g. a TUNE or INNER-VAL subset)."""
    df = ref.copy()
    df["val"] = df["DMS_id"].map(per_assay)
    df = df.dropna(subset=["val"])
    by_uniprot_type = df.groupby(["UniProt_ID", "Selection Type"])["val"].mean()
    return float(by_uniprot_type.groupby("Selection Type").mean().mean())


def per_category(per_assay: dict, ref: pd.DataFrame) -> dict:
    """{category: mean per-assay spearman} for the supplied assays (overfit/diagnostic check)."""
    df = ref.copy()
    df["val"] = df["DMS_id"].map(per_assay)
    df = df.dropna(subset=["val"])
    return {c: float(g["val"].mean()) for c, g in df.groupby("Selection Type")}
