"""Provisioned Remote Evaluator — score heavy/GPU candidates on a Modal backend.

The general capability the agent lacks: evaluate an idea whose scorer is too expensive to run locally
(GPU physics, simulation, big-model inference). Design goals: FAST (deployed warm app, cached expensive
intermediates, throttled volume commits), DISCONNECT-PROOF (progress + result live in the cua-cache
volume — survives the client dying), and TRACKABLE (live streamed progress lines).

Two halves:
  - remote-side (runs in the Modal container): `Progress` (live prints + throttled progress file) and
    `cache_load/cache_save` (skip recomputing expensive intermediates).
  - client-side: `RemoteEvaluator` — deploy(once) -> submit(spawn, detached) -> wait(stream progress
    from the volume, return the checked-completion result).
"""
import json
import os
import subprocess
import tempfile
import time

CACHE_ROOT = "/cache/remote_eval"          # inside the container (volume mounted at /cache)
VOL_ROOT = "/remote_eval"                   # path within the volume (for `modal volume`)


# ---------------- remote-side (inside the Modal container) ----------------
class Progress:
    """Live progress: prints (streams via Modal logs) + writes a throttled progress file to the volume
    (so a disconnected client can still follow along and pick up the result)."""

    def __init__(self, vol, job_id, commit_every=4.0):
        self.vol = vol
        self.job_id = job_id
        self.d = f"{CACHE_ROOT}/{job_id}"
        self.commit_every = commit_every
        self._last = 0.0
        os.makedirs(self.d, exist_ok=True)
        self._status("running")

    def _status(self, state, **kw):
        json.dump({"state": state, "ts": int(time.time()), **kw}, open(f"{self.d}/status.json", "w"))

    def emit(self, msg, **fields):
        print(f"[{self.job_id}] {msg} " + (json.dumps(fields) if fields else ""), flush=True)
        with open(f"{self.d}/progress.jsonl", "a") as f:
            f.write(json.dumps({"t": int(time.time()), "msg": msg, **fields}) + "\n")
        now = time.time()
        if now - self._last > self.commit_every:      # throttle commits — keep it fast
            self.vol.commit()
            self._last = now

    def done(self, result):
        json.dump(result, open(f"{self.d}/result.json", "w"))
        self._status("complete")
        self.vol.commit()

    def failed(self, err):
        self._status("failed", error=str(err)[:2000])
        self.vol.commit()


def cache_load(vol, key):
    vol.reload()   # Modal: a container must reload to see other containers' committed writes
    p = f"{CACHE_ROOT}/cache/{key}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def cache_save(vol, key, val):
    os.makedirs(f"{CACHE_ROOT}/cache", exist_ok=True)
    json.dump(val, open(f"{CACHE_ROOT}/cache/{key}.json", "w"))
    vol.commit()


# ---------------- client-side ----------------
class RemoteEvaluator:
    def __init__(self, app_file, app_name, volume="cua-cache"):
        self.app_file = app_file
        self.app_name = app_name
        self.volume = volume
        self._deployed = False

    def deploy(self):
        if not self._deployed:
            r = subprocess.run(["modal", "deploy", self.app_file], capture_output=True, text=True)
            self._deployed = r.returncode == 0
            if not self._deployed:
                raise RuntimeError(f"modal deploy failed:\n{r.stderr[-1500:]}")
        return self

    def submit(self, fn_name, job_id, **kwargs):
        """Fire-and-forget: spawn the GPU job server-side (survives client disconnect). Returns fast."""
        import modal
        self.deploy()
        call = modal.Function.from_name(self.app_name, fn_name).spawn(job_id=job_id, **kwargs)
        return {"job_id": job_id, "call_id": call.object_id, "state": "submitted"}

    def _pull(self, job_id):
        """Read progress/status/result straight from the volume (works even if the client restarted)."""
        tmp = tempfile.mkdtemp(prefix="reval_")
        subprocess.run(["modal", "volume", "get", self.volume, f"{VOL_ROOT}/{job_id}", tmp, "--force"],
                       capture_output=True, text=True)
        base = os.path.join(tmp, job_id)
        prog, status, result = [], {"state": "absent"}, None
        pj = os.path.join(base, "progress.jsonl")
        if os.path.exists(pj):
            prog = [json.loads(x) for x in open(pj) if x.strip()]
        sj = os.path.join(base, "status.json")
        if os.path.exists(sj):
            status = json.load(open(sj))
        rj = os.path.join(base, "result.json")
        if os.path.exists(rj):
            result = json.load(open(rj))
        return {"status": status.get("state"), "progress": prog, "result": result, "raw_status": status}

    def wait(self, job_id, timeout=3600, poll=8, on_progress=None):
        """Poll the volume, stream new progress lines, return the checked-completion result."""
        seen, t0 = 0, time.time()
        while time.time() - t0 < timeout:
            st = self._pull(job_id)
            for line in st["progress"][seen:]:
                extra = {k: v for k, v in line.items() if k not in ("t", "msg")}
                (on_progress or (lambda m, e: print(f"  ▸ {m} {e or ''}", flush=True)))(line.get("msg"), extra)
            seen = len(st["progress"])
            if st["status"] in ("complete", "failed"):
                # result.json commit can lag status.json by a beat on fast jobs — re-pull briefly
                for _ in range(4):
                    if st["result"] is not None or st["status"] == "failed":
                        break
                    time.sleep(2)
                    st = self._pull(job_id)
                return st
            time.sleep(poll)
        return {"status": "timeout"}
