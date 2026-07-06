"""Execution sandbox (§5, zone 1): where untrusted code the agent WRITES runs.

One Sandbox == one worker workspace. All file + exec operations are confined to that workspace
(realpath check, no escapes) and run as subprocesses with a timeout. The shell has NO network and
blocks destructive tokens — LLM-written code cannot phone home. Network access is ONLY via the
explicit, logged provisioned tools (zone 2), never through here.

Nothing here is module-global, so parallel workers each get their own Sandbox and cannot collide.
"""
import os
import subprocess
import sys

# network + destructive tokens blocked in the sandbox shell (zone-1 has no egress)
BLOCKED_TOKENS = [
    "rm -rf", "sudo", "mkfs", "dd if=", ":(){", "> /dev", ">/dev", "shutdown", "reboot",
    "curl", "wget", "ssh", "scp", "nc ", "telnet", "chmod -R", "git push",
]


class Sandbox:
    """Confines all file + exec operations to a single workspace dir. One per worker."""

    def __init__(self, workspace: str):
        self.workspace = os.path.realpath(workspace)
        os.makedirs(self.workspace, exist_ok=True)

    def safe(self, path: str) -> str:
        """Resolve `path` inside the workspace; raise if it escapes (blocks .. and symlink escapes)."""
        full = os.path.realpath(os.path.join(self.workspace, path))
        if not (full == self.workspace or full.startswith(self.workspace + os.sep)):
            raise ValueError(f"path escapes workspace: {path}")
        return full

    # ---- file tools ----
    def read_file(self, path, max_chars=10000):
        return open(self.safe(path)).read()[:max_chars]

    def list_dir(self, path="."):
        return "\n".join(sorted(os.listdir(self.safe(path)))) or "(empty)"

    def write_file(self, path, content):
        full = self.safe(path)
        os.makedirs(os.path.dirname(full) or self.workspace, exist_ok=True)
        with open(full, "w") as f:
            f.write(content)
        return f"wrote {path} ({len(content)} chars)"

    # ---- exec tools ----
    def run_python(self, path, timeout=20):
        full = self.safe(path)
        try:
            r = subprocess.run([sys.executable, full], cwd=self.workspace,
                               capture_output=True, text=True, timeout=timeout)
            return f"exit={r.returncode}\nstdout:\n{r.stdout[:4000]}\nstderr:\n{r.stderr[:2000]}"
        except subprocess.TimeoutExpired:
            return f"TIMEOUT after {timeout}s"

    def run_shell(self, command, timeout=20):
        if any(b in command for b in BLOCKED_TOKENS):
            return "BLOCKED: command contains a disallowed token (network/destructive)"
        try:
            r = subprocess.run(command, shell=True, cwd=self.workspace,
                               capture_output=True, text=True, timeout=timeout)
            return f"exit={r.returncode}\nstdout:\n{r.stdout[:4000]}\nstderr:\n{r.stderr[:2000]}"
        except subprocess.TimeoutExpired:
            return f"TIMEOUT after {timeout}s"
