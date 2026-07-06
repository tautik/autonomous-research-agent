"""Detached dataset fetcher: downloads (resumable) + verifies, writing progress to a status JSON so a
poller can watch without blocking. The agent NEVER runs this directly — start_dataset_fetch() spawns
it as a background process. This is the "script running in the backend that checks the download and,
once done, verifies it" — the non-blocking half of the agent-triggered fetch flow.

Run:  python -m core.fetch_runner <url> <dest> <expected_size> [suffix] [min_entries]
Status file: <dest>.status.json  →  {state: downloading|complete|failed, bytes, expected, pct, pid, ...}
"""
import json
import os
import shutil
import subprocess
import sys
import time

from core.provisioned import is_allowed, verify_zip


def status_path(dest):
    return dest + ".status.json"


def write_status(dest, **kw):
    kw.setdefault("pid", os.getpid())
    kw["ts"] = int(time.time())
    tmp = status_path(dest) + ".tmp"
    json.dump(kw, open(tmp, "w"))
    os.replace(tmp, status_path(dest))


def run(url, dest, expected_size, suffix=None, min_entries=1):
    if not is_allowed(url):
        write_status(dest, state="failed", reason=f"source not on allow-list: {url}")
        return
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"
    pos0 = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    write_status(dest, state="downloading", bytes=pos0, expected=expected_size,
                 pct=round(100 * pos0 / expected_size, 1) if expected_size else None)

    # Prefer aria2c: multi-connection SEGMENTED download (~10x curl on range-capable hosts like Figshare/
    # HF); fall back to curl (which also succeeds against research hosts whose cert chain certifi rejects).
    # Both resume (-c / -C -) and retry. Trusted zone-2 code, already allow-list-gated above.
    if shutil.which("aria2c"):
        d = os.path.dirname(os.path.abspath(tmp)) or "."
        cmd = ["aria2c", "-x16", "-s16", "-c", "--max-tries=8", "--retry-wait=5",
               "--allow-overwrite=true", "--auto-file-renaming=false", "-d", d,
               "-o", os.path.basename(tmp), url]
    else:
        cmd = ["curl", "-fsSL", "-C", "-", "--retry", "8", "--retry-delay", "5", "-o", tmp, url]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while proc.poll() is None:
        time.sleep(2)
        cur = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        write_status(dest, state="downloading", bytes=cur, expected=expected_size,
                     pct=round(100 * cur / expected_size, 1) if expected_size else None)

    size = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    # TRUST the downloader's exit code for completeness: curl/aria2 return 0 only on a fully-received file.
    # expected_size is an ADVISORY progress hint (often the agent's guess) — NEVER gate completion on it,
    # or a wrong guess falsely marks a good download "incomplete". (This + writing "complete" below are the
    # two bugs that made prior downloads appear perpetually "partial".)
    if proc.returncode == 0 and size > 0:
        os.replace(tmp, dest)
        # Verify integrity for archives BEFORE marking complete (the corrupt-zip lesson). A downloader can
        # exit 0 on a byte-complete-but-internally-corrupt archive, so exit code alone isn't enough here.
        if suffix or dest.endswith(".zip"):
            v = verify_zip(dest, expected_size=expected_size, suffix=suffix, min_entries=min_entries)
            if not v["ok"]:
                os.remove(dest)  # cleanup corrupt download
                write_status(dest, state="failed", reason=f"verify failed: {v.get('reason')}")
                return
            write_status(dest, state="complete", verified=True, bytes=size, expected=expected_size,
                         pct=100.0, path=dest)
            return
        write_status(dest, state="complete", bytes=size, expected=expected_size, pct=100.0)
        return
    # download failed — keep the .part for the next resume; never expose a corrupt dest
    write_status(dest, state="failed",
                 reason=f"downloader exit {proc.returncode}; got {size}/{expected_size or '?'} bytes (partial kept for resume)",
                 bytes=size, expected=expected_size)
    return


if __name__ == "__main__":
    a = sys.argv
    run(a[1], a[2], int(a[3]) or None,
        suffix=(a[4] if len(a) > 4 else None),
        min_entries=(int(a[5]) if len(a) > 5 else 1))
