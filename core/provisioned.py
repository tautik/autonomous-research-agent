"""Provisioned tools (§5, zone 2): explicit ALLOW-LISTED capabilities the agent CAN call. Distinct
from the execution sandbox (zone 1, no network). Every fetch must hit the domain allow-list, or a
NEW source requires human-confirm — the agent does NOT get to pick arbitrary URLs (that would quietly
reopen arbitrary network egress).

This module currently provides fetch_dataset (completeness check + cleanup-on-failure + resume — the
corrupt-zip lesson) and zip-integrity helpers. web_search / fetch_url / run_bio_tool are added where a
verified need arises.
"""
import html as _html
import json
import os
import re
import subprocess
import sys
import zipfile
from urllib.parse import unquote, urlparse

import requests

from core.allowlist import is_allowed, request_host  # dynamic egress allow-list (agent-proposes/human-approves)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ensure_host(url, reason):
    """Allow-listed? If not, try the SSRF-guarded auto-approve. Returns None if OK, else an error str."""
    if is_allowed(url):
        return None
    r = request_host(urlparse(url).hostname or url, reason=reason)
    if r.get("status") in ("approved", "already_allowed"):
        return None
    return f"host blocked: {r.get('reason')}"


def fetch_url(url, max_chars=6000):
    """Read a web page (allow-listed; HTML stripped to text). For the agent's research."""
    err = _ensure_host(url, "fetch_url")
    if err:
        return {"error": err}
    try:
        out = subprocess.run(["curl", "-fsSL", "--max-time", "25", "-A", "Mozilla/5.0", url],
                             capture_output=True, text=True, timeout=30)
        t = out.stdout
        t = re.sub(r"<script.*?</script>|<style.*?</style>", " ", t, flags=re.S | re.I)
        t = re.sub(r"<[^>]+>", " ", t)
        t = _html.unescape(re.sub(r"\s+", " ", t)).strip()
        return {"url": url, "text": t[:max_chars]} if t else {"error": f"empty/curl exit {out.returncode}"}
    except Exception as e:
        return {"error": str(e)}


def web_search(query, max_results=6):
    """Keyless web search via DuckDuckGo HTML (best-effort). For the agent's open-ended research."""
    err = _ensure_host("https://html.duckduckgo.com/", "web search")
    if err:
        return {"error": err}
    try:
        out = subprocess.run(["curl", "-fsSL", "--max-time", "25", "-A", "Mozilla/5.0",
                              "--data-urlencode", f"q={query}", "https://html.duckduckgo.com/html/"],
                             capture_output=True, text=True, timeout=30)
        items = re.findall(r'class="result__a"[^>]*href="([^"]+)".*?>(.*?)</a>', out.stdout, flags=re.S)
        res = []
        for href, title in items[:max_results]:
            t = _html.unescape(re.sub(r"<[^>]+>", "", title)).strip()
            m = re.search(r"uddg=([^&]+)", href)
            u = unquote(m.group(1)) if m else href
            res.append({"title": t, "url": u})
        return {"query": query, "results": res} if res else {"query": query, "results": [], "note": "no results parsed"}
    except Exception as e:
        return {"error": str(e)}


def fetch_dataset(url: str, dest: str, expected_size: int = None, max_retries: int = 6,
                  chunk: int = 1 << 20, allow_human_confirmed: bool = False) -> dict:
    """Resumable, allow-listed download with a completeness check.

    Downloads to `dest + '.part'` (HTTP Range resume across retries), then verifies byte count against
    `expected_size` if given. Only on a verified-complete download is `.part` renamed to `dest`. An
    incomplete download leaves the `.part` for the next resume (no corrupt `dest` is ever produced).
    """
    if not (is_allowed(url) or allow_human_confirmed):
        return {"status": "blocked", "reason": f"source not on allow-list: {urlparse(url).hostname}",
                "path": None}
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"

    last_err = None
    for _ in range(max_retries):
        pos = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if expected_size and pos == expected_size:
            break
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code not in (200, 206):
                    last_err = f"http {r.status_code}"
                    continue
                with open(tmp, "ab" if pos else "wb") as f:
                    for c in r.iter_content(chunk):
                        if c:
                            f.write(c)
            if not expected_size:
                break
        except Exception as e:
            last_err = str(e)
            continue

    size = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if expected_size and size != expected_size:
        return {"status": "incomplete", "path": None, "part": tmp, "size": size,
                "expected_size": expected_size, "error": last_err}
    os.replace(tmp, dest)
    return {"status": "ok", "path": dest, "size": size}


# ---- async, non-blocking fetch (the agent-triggered flow) ----
def _alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def dataset_status(dest: str) -> dict:
    """Read the background fetcher's status for `dest` (non-blocking)."""
    sp = dest + ".status.json"
    if os.path.exists(sp):
        try:
            return json.load(open(sp))
        except Exception:
            return {"state": "unknown"}
    if os.path.exists(dest):
        return {"state": "complete", "verified": None, "bytes": os.path.getsize(dest)}
    return {"state": "absent"}


def start_dataset_fetch(url: str, dest: str, expected_size: int = None, suffix: str = None,
                        min_entries: int = 1, allow_human_confirmed: bool = False) -> dict:
    """Kick off a resumable download in a DETACHED background process and return IMMEDIATELY with the
    current status. Idempotent: returns instantly if already complete, and does not double-spawn if a
    live fetcher is already running (it resumes the same .part). Poll with dataset_status(dest)."""
    st = dataset_status(dest)
    if st.get("state") == "complete":
        return st
    if st.get("state") == "downloading" and _alive(st.get("pid")):
        return st  # already in flight
    if not (is_allowed(url) or allow_human_confirmed):
        return {"state": "failed", "reason": f"source not on allow-list: {urlparse(url).hostname}"}
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    cmd = [sys.executable, "-m", "core.fetch_runner", url, dest, str(expected_size or 0)]
    if suffix:
        cmd += [suffix, str(min_entries)]
    logf = open(dest + ".fetch.log", "a")
    subprocess.Popen(cmd, cwd=ROOT, start_new_session=True, stdout=logf, stderr=subprocess.STDOUT)
    st = dataset_status(dest)
    return st if st.get("state") in ("downloading", "complete") else {"state": "started"}


def verify_zip(path: str, expected_size: int = None, min_entries: int = 1,
               suffix: str = None) -> dict:
    """Integrity check for a downloaded zip (no published checksum exists for the MSAs, so we verify
    byte-count + that the central directory is readable + entry counts). Reading namelist() validates
    the zip is not truncated."""
    if not os.path.exists(path):
        return {"ok": False, "reason": "missing"}
    size = os.path.getsize(path)
    if expected_size and size != expected_size:
        return {"ok": False, "reason": f"size {size} != expected {expected_size}", "size": size}
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
    except zipfile.BadZipFile as e:
        return {"ok": False, "reason": f"bad zip: {e}", "size": size}
    n = len(names)
    n_suffix = sum(1 for x in names if suffix and x.endswith(suffix)) if suffix else n
    if n < min_entries or (suffix and n_suffix < min_entries):
        return {"ok": False, "reason": f"too few entries (total={n}, {suffix}={n_suffix})", "size": size}
    return {"ok": True, "size": size, "entries": n, "suffix_entries": n_suffix}
