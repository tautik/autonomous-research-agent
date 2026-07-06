"""Build 1A: detached heavy-compute tools + loop-guard exemption. Offline — modal is monkeypatched, so
no Modal/GPU/spend. Verifies GPU-tier routing, poll (+log tail), and that poll_cua_job is never blocked."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import core.cua_detached as cd
from core.loop_guard import LoopGuard

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


# ---- monkeypatch modal so start_detached/poll_detached run offline ----
captured = {}


class _FakeCall:
    object_id = "call-abc"


class _FakeFn:
    def __init__(self, name):
        self.name = name

    def spawn(self, jid, pip, commands):
        captured["spawn_fn"] = self.name
        captured["jid"] = jid
        return _FakeCall()

    def remote(self, job_id, tail=None):
        if self.name == "read_status":
            return {"state": "complete", "job_id": job_id, "returncode": 0}
        if self.name == "read_log":
            return "LOGTAIL:" + str(tail)
        return {}


cd._ensure_deployed = lambda: None
cd.modal.Function.from_name = staticmethod(lambda app, name: _FakeFn(name))

# ---- GPU-tier routing: cheapest box that fits ----
for gpu, expect_fn in [("cpu", "cua_job_cpu"), ("none", "cua_job_cpu"), ("a10g", "cua_job_a10g"),
                       ("h100", "cua_job"), ("H100", "cua_job")]:
    r = cd.start_detached("echo hi", gpu=gpu, job_id="j1")
    check(f"start_detached gpu={gpu!r} -> {expect_fn}", captured["spawn_fn"] == expect_fn)
check("start_detached returns a job_id + running state", r["job_id"] == "j1" and r["state"] == "running")

# ---- poll: checked status + optional log tail ----
s = cd.poll_detached("j1", tail=500)
check("poll returns the checked completion state", s["state"] == "complete")
check("poll with tail attaches a log tail", s.get("log_tail") == "LOGTAIL:500")
s0 = cd.poll_detached("j1")
check("poll without tail omits log", "log_tail" not in s0)

# ---- loop-guard NEVER blocks repeated polling (legitimate) ----
lg = LoopGuard()
blocked = any(lg.check("poll_cua_job", {"job_id": "j1"}) for _ in range(10))
check("poll_cua_job is exempt from the loop-guard (10 identical polls, 0 blocked)", not blocked)
# sanity: a normal repeated tool DOES get blocked (guard still works)
lg2 = LoopGuard()
got_blocked = any(lg2.check("read_file", {"path": "x"}) for _ in range(5))
check("a normal repeated call still gets loop-guard-blocked (guard intact)", got_blocked)

# ---- wait-poll: ONE call blocks until terminal (so a long job costs few steps, not hundreds) ----
_calls = {"n": 0}


class _WaitFn:
    def __init__(self, name):
        self.name = name

    def remote(self, job_id, tail=None):
        if self.name == "read_status":
            _calls["n"] += 1
            return {"state": "running"} if _calls["n"] < 3 else {"state": "complete", "returncode": 0}
        return ""


cd.modal.Function.from_name = staticmethod(lambda app, name: _WaitFn(name))
cd.time.sleep = lambda s: None  # don't actually sleep in the test
w = cd.poll_detached("jw", wait_s=100)
check("wait-poll blocks until terminal in ONE call (polled >1x -> complete)",
      w["state"] == "complete" and _calls["n"] >= 3)

print(f"\n[PASS] test_detached — {n_pass} checks")
