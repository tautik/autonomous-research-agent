"""CUA — the agent's Compute-Using-Agent dev environment (the EXECUTION arm).

When the agent discovers a lever it can't run in the local sandbox (e.g. a GPU model like PoET), CUA
gives it a Modal GPU sandbox to actually run it: a custom image (pip/apt), an optional GPU, the
persistent `cua-cache` Volume, and shell exec with stdout/stderr. The agent writes the setup + the
job; CUA runs it on Modal and returns output. SEALED data is never mounted here (integrity preserved);
network egress lives inside Modal's isolated cloud container, not on our machine.

Verified against Modal 1.5+ (mid-2026): Sandbox.create(image, gpu="A100", volumes, timeout, app) ->
sb.exec(*cmd) -> ContainerProcess(.stdout.read(), .wait(), .returncode); sb.terminate().
Auth: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET / MODAL_ENVIRONMENT from .env. GPU is a STRING.
"""
import os


class CUA:
    def __init__(self, *, gpu=None, python_version="3.13", pip=(), apt=(), run_commands=(),
                 timeout=1800, volume="cua-cache", mount="/cache", app_name="cua-agent"):
        self.gpu = gpu
        self.python_version = python_version
        self.pip = list(pip)
        self.apt = list(apt)
        self.run_commands = list(run_commands)
        self.timeout = timeout
        self.volume = volume
        self.mount = mount
        self.app_name = app_name
        self.sb = None

    def start(self):
        import modal
        if not os.environ.get("MODAL_TOKEN_ID"):
            raise RuntimeError("MODAL_TOKEN_ID not set (source .env)")
        app = modal.App.lookup(self.app_name, create_if_missing=True)
        img = modal.Image.debian_slim(python_version=self.python_version)
        if self.apt:
            img = img.apt_install(*self.apt)
        if self.pip:
            img = img.pip_install(*self.pip)
        for c in self.run_commands:
            img = img.run_commands(c)
        volumes = {self.mount: modal.Volume.from_name(self.volume, create_if_missing=True)}
        self.sb = modal.Sandbox.create(image=img, gpu=self.gpu, volumes=volumes,
                                       timeout=self.timeout, app=app)
        return self

    def run(self, *cmd, timeout=None):
        """Run one command in the sandbox; return {returncode, stdout, stderr}.

        HARD client-side wall: `p.stdout.read()`/`p.wait()` can block forever if the remote exec hangs
        (a stalled conda solve / model download froze a whole run for ~1h once). We run the read+wait in a
        daemon thread and, if it exceeds the timeout, TERMINATE the sandbox and return an error instead of
        freezing — so a bad box call can never wedge the agent loop."""
        import threading
        if self.sb is None:
            self.start()
        limit = (timeout or self.timeout)
        result = {}

        def _do():
            try:
                p = self.sb.exec(*cmd, timeout=timeout)
                out, err = p.stdout.read(), p.stderr.read()
                p.wait()
                result.update({"returncode": p.returncode, "stdout": out, "stderr": err})
            except Exception as e:
                result.update({"returncode": -1, "stdout": "", "stderr": f"exec error: {e}"})

        th = threading.Thread(target=_do, daemon=True)
        th.start()
        th.join(limit + 60)                      # client wall = sandbox timeout + 60s grace
        if th.is_alive():                        # remote exec hung and never closed its streams
            self.stop()                          # kill the sandbox so the read unblocks / dies with it
            return {"returncode": -1, "stdout": "",
                    "stderr": f"CUA hard timeout after {limit + 60}s — hung exec, sandbox terminated"}
        return result or {"returncode": -1, "stdout": "", "stderr": "no result"}

    def stop(self):
        if self.sb is not None:
            try:
                self.sb.terminate()
            except Exception:
                pass
            self.sb = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()
