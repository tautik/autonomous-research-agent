"""CUA test: the agent's Modal dev environment runs commands (auth + Sandbox plumbing).

Default: a CPU sandbox (cheap, ~$0) validating auth + exec + volume. With --gpu: a small GPU smoke
(nvidia-smi) to confirm GPU works (costs a little). Run:
  set -a; source .env; set +a
  uv run python tests/test_cua.py            # cpu plumbing
  uv run python tests/test_cua.py --gpu      # + gpu smoke
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.cua import CUA

results = []


def check(n, c, e=""):
    results.append(c)
    print(f"[{'PASS' if c else 'FAIL'}] {n}  {e}")


# --- CPU plumbing (auth + exec + volume mount) ---
cua = CUA(timeout=300)
try:
    cua.start()
    r = cua.run("python", "-c", "print(2+2)")
    check("CUA runs a command (returncode 0)", r["returncode"] == 0, r.get("stderr", "")[:120])
    check("CUA returns stdout", "4" in r["stdout"], repr(r["stdout"])[:80])
    rv = cua.run("sh", "-c", "ls -d /cache && echo MOUNT_OK")
    check("cua-cache volume mounted at /cache", "MOUNT_OK" in rv["stdout"], rv.get("stderr", "")[:120])
finally:
    cua.stop()

# --- optional GPU smoke ---
if "--gpu" in sys.argv:
    g = CUA(gpu="L4", timeout=600)
    try:
        g.start()
        r = g.run("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
        check("GPU sandbox sees a GPU", r["returncode"] == 0 and len(r["stdout"].strip()) > 0,
              r["stdout"].strip()[:60] or r.get("stderr", "")[:120])
    finally:
        g.stop()

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
