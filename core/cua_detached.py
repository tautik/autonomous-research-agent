"""Detached CUA — long Modal GPU jobs that SURVIVE client disconnect (the §12 lesson).

Unlike core/cua.py (blocking Sandbox.exec, fine for short jobs), this uses the fire-and-forget pattern:
  - cua_job runs server-side on H100, writes a CHECKED COMPLETION SIGNAL to the cua-cache volume
    (/cache/jobs/<id>/status.json) and commits it — so completion is verifiable even if the client died.
  - start_detached(...) deploys the app + spawns the job (returns immediately with a job_id).
  - poll_detached(id) reads the status from the volume — never assumes "done" without the checked signal.

Deploy/run:  set -a; source .env; set +a;  modal run core/cua_detached.py     # smoke (spawn + poll)
Programmatic: from core.cua_detached import start_detached, poll_detached
"""
import json
import os
import subprocess
import time

import modal

app = modal.App("cua-detached")
image = modal.Image.debian_slim(python_version="3.11").apt_install("git", "wget", "curl")
vol = modal.Volume.from_name("cua-cache", create_if_missing=True)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_job(job_id, pip, commands):
    """Shared body: run pip + a bash SCRIPT (whole block, so heredocs/&&/multi-line work), writing a
    checked completion signal + a tailable log to the volume. Runs server-side; survives client death."""
    d = f"/cache/jobs/{job_id}"
    os.makedirs(d, exist_ok=True)

    def status(**kw):
        json.dump({"job_id": job_id, **kw}, open(f"{d}/status.json", "w"))
        vol.commit()

    status(state="running", ts=time.time())
    log = open(f"{d}/log.txt", "w")
    rc = 0
    if pip:
        rc = subprocess.run(["pip", "install", *pip], stdout=log, stderr=log).returncode
    if rc == 0:
        # run non-blocking + commit the volume every ~20s so read_log shows LIVE progress (not just at end)
        proc = subprocess.Popen(["bash", "-c", commands], stdout=log, stderr=subprocess.STDOUT)  # ONE script
        while proc.poll() is None:
            log.flush()
            try:
                vol.commit()
            except Exception:
                pass
            time.sleep(20)
        rc = proc.returncode
    log.flush()
    log.close()
    vol.commit()
    status(state="complete" if rc == 0 else "failed", returncode=rc, ts=time.time())
    return {"job_id": job_id, "returncode": rc}


# GPU tiers so the agent picks the cheapest box that fits the job (cost = per-item time x count x $/hr).
@app.function(image=image, volumes={"/cache": vol}, timeout=6 * 3600)
def cua_job_cpu(job_id: str, pip: list, commands: str):
    return _run_job(job_id, pip, commands)


@app.function(image=image, gpu="A10G", volumes={"/cache": vol}, timeout=6 * 3600)
def cua_job_a10g(job_id: str, pip: list, commands: str):
    return _run_job(job_id, pip, commands)


@app.function(image=image, gpu="H100", volumes={"/cache": vol}, timeout=6 * 3600)
def cua_job(job_id: str, pip: list, commands: str):
    return _run_job(job_id, pip, commands)


# Pre-staged MLIP image (torch+CUDA+materials stack baked in) — no per-job install, no libnvrtc error.
try:
    from core.images import mlip_image
except Exception:
    mlip_image = image  # fallback so the app still imports if images.py is unavailable


# cpu=16: phono3py's κ SOLVE is CPU-bound (OpenMP) — the MLIP force step is the only GPU part. Give it
# cores so κ isn't bottlenecked on 2 default vCPUs; a cheap GPU (A10G) is plenty for the force evals.
@app.function(image=mlip_image, gpu="A10G", cpu=16, volumes={"/cache": vol}, timeout=6 * 3600)
def cua_job_mlip_a10g(job_id: str, pip: list, commands: str):
    return _run_job(job_id, pip, commands)


@app.function(image=mlip_image, gpu="H100", cpu=16, volumes={"/cache": vol}, timeout=6 * 3600)
def cua_job_mlip_h100(job_id: str, pip: list, commands: str):
    return _run_job(job_id, pip, commands)


_GPU_FN = {"": "cua_job_cpu", "none": "cua_job_cpu", "cpu": "cua_job_cpu",
           "a10g": "cua_job_a10g", "h100": "cua_job"}


def _fn_name(gpu, image_tag):
    if str(image_tag).lower() == "mlip":            # pre-staged MLIP image (no install, no libnvrtc)
        return "cua_job_mlip_h100" if str(gpu).lower() == "h100" else "cua_job_mlip_a10g"
    return _GPU_FN.get(str(gpu).lower(), "cua_job")


@app.function(image=image, volumes={"/cache": vol})
def read_status(job_id: str):
    vol.reload()
    p = f"/cache/jobs/{job_id}/status.json"
    return json.load(open(p)) if os.path.exists(p) else {"state": "absent"}


@app.function(image=image, volumes={"/cache": vol})
def read_log(job_id: str, tail: int = 3000):
    vol.reload()
    p = f"/cache/jobs/{job_id}/log.txt"
    return open(p).read()[-tail:] if os.path.exists(p) else ""


# ---- client-side helpers (deploy once, then spawn/poll independent of any client) ----
def _ensure_deployed():
    subprocess.run(["modal", "deploy", os.path.relpath(__file__, ROOT)], cwd=ROOT,
                   capture_output=True, text=True)


def start_detached(commands, pip=(), gpu="h100", image_tag=None, job_id=None):
    """Spawn a detached job on the chosen GPU tier (cpu/a10g/h100). image_tag='mlip' uses the pre-staged
    MLIP image (torch+CUDA+materials baked in — no per-job install, no libnvrtc error). Returns a job_id."""
    _ensure_deployed()
    fn = modal.Function.from_name("cua-detached", _fn_name(gpu, image_tag))
    jid = job_id or f"job-{int(time.time())}"
    call = fn.spawn(jid, list(pip), commands)
    return {"job_id": jid, "call_id": call.object_id, "state": "running",
            "gpu": str(gpu).lower(), "image": str(image_tag or "base")}


def poll_detached(job_id, tail=0, wait_s=0):
    """Read the checked completion signal (survives client disconnect). If wait_s>0, BLOCK up to wait_s
    (polling every 15s) until the job reaches a terminal state — so one poll call covers minutes of waiting
    and doesn't burn a step per check. Optional log tail for progress."""
    rs = modal.Function.from_name("cua-detached", "read_status")
    deadline = time.monotonic() + max(0, wait_s)
    while True:
        out = rs.remote(job_id)
        if out.get("state") in ("complete", "failed", "absent") or time.monotonic() >= deadline:
            break
        time.sleep(15)
    if tail:
        try:
            out["log_tail"] = modal.Function.from_name("cua-detached", "read_log").remote(job_id, tail)
        except Exception:
            pass
    return out


@app.local_entrypoint()
def main():
    jid = f"smoke-{int(time.time())}"
    print("spawning detached H100 job:", jid)
    call = cua_job.spawn(jid, [], "nvidia-smi --query-gpu=name --format=csv,noheader && echo JOB_DONE")
    print("spawned call:", call.object_id, "— client can now disconnect; job runs server-side")
    for _ in range(60):
        s = read_status.remote(jid)
        print("status:", s)
        if s.get("state") in ("complete", "failed"):
            break
        time.sleep(10)
