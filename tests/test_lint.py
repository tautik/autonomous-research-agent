"""Static LINT GATE — the systemic prevention for the bug CLASS that caused the fetch_runner stall.

The `last_err` bug was an UNDEFINED NAME in an error branch that never ran until a real download failed —
so happy-path unit tests missed it entirely. A static check catches that whole class instantly. This gate
fails the build if any real-bug pyflakes rule triggers:
  F821 undefined-name (the last_err class) · F811 redefinition · F823 use-before-assignment
Run it before every campaign / from-scratch run so this can't recur.
Run: uv run python tests/test_lint.py
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = ["core", "tasks", "run_agent.py"]

r = subprocess.run(["uv", "run", "--with", "ruff", "ruff", "check", "--select", "F821,F811,F823", *TARGETS],
                   cwd=ROOT, capture_output=True, text=True)
clean = r.returncode == 0
print((r.stdout or r.stderr)[-2000:] if not clean else
      "no undefined-name (F821) / redefinition (F811) / use-before-assign (F823) bugs")
print(f"\n[{'PASS' if clean else 'FAIL'}] real-bug lint gate over {TARGETS}")
sys.exit(0 if clean else 1)
