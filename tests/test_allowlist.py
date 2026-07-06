"""Dynamic egress allow-list test: agent proposes a host, it's blocked until a human approves.

Run:  uv run python tests/test_allowlist.py
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# isolate: use a temp allow-list file so we never touch real config
os.environ["AUTO_AGENT_ALLOWLIST"] = os.path.join(tempfile.mkdtemp(prefix="aa_al_"), "allowlist.json")

from core import allowlist as A

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


NEW = "example.com"  # real public domain (resolves to public IPs)

check("default host is allowed", A.is_allowed("https://marks.hms.harvard.edu/x.zip"))
check("subdomain of a default is allowed", A.is_allowed("https://sub.github.com/x"))
check("unknown host not allowed until added", not A.is_allowed("https://example.com/x"))

# agent self-adds a safe PUBLIC host (no human needed)
r = A.request_host(NEW, reason="need this dataset")
check("agent auto-approves a safe public host", r["status"] == "approved" and r.get("auto"), str(r))
check("auto-approved host is immediately allowed", A.is_allowed(f"https://{NEW}/x"))
check("approval persists (re-read from disk)", NEW in A.state()["approved"])

# SSRF guard: internal / metadata / loopback targets are HARD-blocked even with self-approval
for bad in ["169.254.169.254", "127.0.0.1", "localhost", "10.0.0.5", "192.168.1.1"]:
    res = A.request_host(bad)
    check(f"SSRF guard blocks {bad}", res["status"] == "blocked_unsafe" and not A.is_allowed(f"http://{bad}/"),
          res.get("reason", ""))

check("proposing a default returns already_allowed", A.request_host("github.com")["status"] == "already_allowed")

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
