"""Registry of agent-fetchable datasets for the indel task.

The planner requests a dataset by NAME (e.g. 'proteingym_msa') — it never supplies a URL. Every source
here is on the §5 domain allow-list. This is how the agent acquires the MSA signal ITSELF: it
discovers it's signal-bound, calls request_dataset('proteingym_msa'), polls, then uses it — rather
than the builder pre-staging it. The bytes may already be cached (instant), but the decision is the
agent's.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")

DATASETS = {
    "proteingym_msa": {
        "url": "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_msa_files.zip",
        "dest": os.path.join(DATA, "DMS_msa_files.zip"),
        "expected_size": 1_504_361_305,   # verified 2026-06-30; no published checksum
        "suffix": ".a2m",
        "min_entries": 50,
        "why": "evolutionary/MSA signal for the SIGNAL surface (scoring indels against an alignment)",
    },
}
