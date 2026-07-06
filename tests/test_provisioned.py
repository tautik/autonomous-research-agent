"""Async data-acquisition test (agent-triggered fetch flow).

Proves: domain allow-list enforcement, non-blocking background fetch with a status file, completion +
integrity verification, and idempotency. Uses the small (6.7 MB) ProteinGym indel DMS zip as a stand-in
for the big MSA archive so the test is quick. Needs network. Run: uv run python tests/test_provisioned.py
"""
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.provisioned import dataset_status, is_allowed, start_dataset_fetch

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


# --- allow-list ---
check("allow-list permits the ProteinGym host", is_allowed("https://marks.hms.harvard.edu/x.zip"))
check("allow-list blocks an arbitrary host", not is_allowed("https://evil.example.com/x.zip"))

# --- a non-allow-listed fetch is refused (no egress) ---
dest_blocked = os.path.join(tempfile.mkdtemp(prefix="aa_fetch_"), "x.zip")
st = start_dataset_fetch("https://evil.example.com/x.zip", dest_blocked, expected_size=10)
check("non-allow-listed fetch refused", st.get("state") == "failed", st.get("reason", ""))

# --- non-blocking background fetch of a small allow-listed file, polled to completion ---
URL = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_indels.zip"
SIZE = 6_709_750
base = tempfile.mkdtemp(prefix="aa_fetch_")
dest = os.path.join(base, "DMS_ProteinGym_indels.zip")

st = start_dataset_fetch(URL, dest, expected_size=SIZE, suffix=".csv", min_entries=50)
check("fetch returns immediately (non-blocking)", st.get("state") in ("downloading", "started", "complete"),
      f"initial state={st.get('state')}")

deadline = time.time() + 180
final = st
while time.time() < deadline:
    final = dataset_status(dest)
    if final.get("state") in ("complete", "failed"):
        break
    time.sleep(2)

check("fetch completed", final.get("state") == "complete", str(final))
check("download is byte-exact + verified", final.get("verified") is True and final.get("bytes") == SIZE,
      f"bytes={final.get('bytes')}")
check("dest file exists on disk", os.path.exists(dest))

# --- idempotent: re-request returns complete instantly, no re-download ---
st2 = start_dataset_fetch(URL, dest, expected_size=SIZE, suffix=".csv", min_entries=50)
check("idempotent re-request -> instant complete", st2.get("state") == "complete")

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
