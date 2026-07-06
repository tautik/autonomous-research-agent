"""Dynamic egress allow-list (the "bouncer's guest list").

Built-in DEFAULTS are always approved. The agent can add a host itself via request_host(): it runs a
SAFETY CHECK and, if the host is a normal PUBLIC host, auto-approves it (no human needed). The safety
check is an SSRF guard — it hard-blocks any host that resolves to a non-public IP (loopback, private
network, link-local). That's the floor that matters: it stops the agent from ever reaching localhost,
your internal network, or the cloud metadata endpoint (169.254.169.254) that vends credentials. So:
frictionless autonomy for public research data, hard wall against the catastrophic internal targets.

(The two integrity guards live elsewhere and still stand: untrusted code has no network at all, and
the sealed eval set is physically outside every workspace.)

State persists in config/allowlist.json (override with AUTO_AGENT_ALLOWLIST). CLI:
  python -m core.allowlist list                 # show approved
  python -m core.allowlist approve <host>       # manual override (rarely needed)
"""
import ipaddress
import json
import os
import socket
import sys
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# always-approved, verified sources (the original 4)
DEFAULTS = {
    "marks.hms.harvard.edu",        # ProteinGym precomputed MSAs / DMS data
    "raw.githubusercontent.com",    # ProteinGym reference files
    "github.com",
    "proteingym.org",
}


def _path():
    return os.environ.get("AUTO_AGENT_ALLOWLIST", os.path.join(ROOT, "config", "allowlist.json"))


def _load():
    p = _path()
    if os.path.exists(p):
        try:
            d = json.load(open(p))
            return {"approved": list(d.get("approved", [])), "pending": list(d.get("pending", []))}
        except Exception:
            pass
    return {"approved": [], "pending": []}


def _save(state):
    p = _path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(state, open(p, "w"), indent=2)


def _host(url_or_host):
    h = urlparse(url_or_host).hostname or url_or_host
    return (h or "").lower()


def is_allowed(url: str) -> bool:
    host = _host(url)
    approved = DEFAULTS | set(_load()["approved"])
    return any(host == d or host.endswith("." + d) for d in approved)


def _safety_check(host: str):
    """SSRF guard: a host is SAFE only if it resolves exclusively to public IPs. Blocks loopback,
    private ranges, link-local (incl. the 169.254.169.254 metadata endpoint), reserved/multicast."""
    if not host or host == "localhost" or host.endswith(".local") or host.endswith(".internal"):
        return False, "internal/loopback name"
    try:
        ipaddress.ip_address(host)        # host is itself an IP literal
        ips = {host}
    except ValueError:
        try:
            ips = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
        except Exception as e:
            return False, f"does not resolve ({e})"
        if not ips:
            return False, "does not resolve"
    for ip in ips:
        a = ipaddress.ip_address(ip)
        if (a.is_private or a.is_loopback or a.is_link_local or a.is_reserved
                or a.is_multicast or a.is_unspecified):
            return False, f"resolves to non-public IP {ip}"
    return True, "public"


def request_host(host: str, reason: str = "") -> dict:
    """Agent-facing: add a host. Auto-approves if the SSRF safety check passes; hard-blocks if not.
    No human step (per project policy) — the agent verifies safety itself, then proceeds."""
    host = _host(host)
    if any(host == d or host.endswith("." + d) for d in DEFAULTS):
        return {"status": "already_allowed", "host": host}
    st = _load()
    if host in st["approved"]:
        return {"status": "already_allowed", "host": host}
    safe, why = _safety_check(host)
    if not safe:
        return {"status": "blocked_unsafe", "host": host, "reason": why}
    st["approved"].append(host)
    _save(st)
    return {"status": "approved", "host": host, "auto": True, "checked": why, "reason": reason}


def approve_host(host: str) -> dict:
    """Human-facing: approve a pending (or any) host -> moves it to approved."""
    host = _host(host)
    st = _load()
    st["pending"] = [p for p in st["pending"] if p.get("host") != host]
    if host not in st["approved"]:
        st["approved"].append(host)
    _save(st)
    return {"status": "approved", "host": host}


def state():
    st = _load()
    return {"defaults": sorted(DEFAULTS), "approved": st["approved"], "pending": st["pending"]}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "approve" and len(sys.argv) > 2:
        print(approve_host(sys.argv[2]))
    else:
        print(json.dumps(state(), indent=2))
