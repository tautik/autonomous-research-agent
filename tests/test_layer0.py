"""Layer 0 deterministic cheap test (NO network, NO spend).

Proves: workspace confinement, sandbox exec, loop-guard v1 (both checks), per-worker isolation.
Run:  uv run python tests/test_layer0.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace

from core.loop_guard import LoopGuard
from core.sandbox import Sandbox
from core.spend import extract_cost

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, cond):
    results.append((name, cond))
    print(f"[{PASS if cond else FAIL}] {name}")


# --- sandbox: confinement ---
base = tempfile.mkdtemp(prefix="aa_test_")
sb = Sandbox(os.path.join(base, "ws"))
sb.write_file("a.txt", "hello")
check("write+read inside workspace", sb.read_file("a.txt") == "hello")

escaped = False
try:
    sb.safe("../../etc/passwd")
except ValueError:
    escaped = True
check("path escape blocked (../../etc/passwd)", escaped)

abs_escaped = False
try:
    sb.safe("/etc/passwd")
except ValueError:
    abs_escaped = True
check("absolute path escape blocked (/etc/passwd)", abs_escaped)

# --- sandbox: exec + network block ---
sb.write_file("hi.py", "print(2+2)")
out = sb.run_python("hi.py")
check("run_python executes (4 in output)", "4" in out and "exit=0" in out)
check("run_shell blocks network token (curl)", "BLOCKED" in sb.run_shell("curl http://x"))
check("run_shell blocks destructive token (rm -rf)", "BLOCKED" in sb.run_shell("rm -rf /"))

# --- loop-guard v1 ---
lg = LoopGuard(max_exact=2, max_target=8)
r = [lg.check("read_file", {"path": "x"}) for _ in range(3)]
check("exact-repeat fires on 3rd identical call", r[0] is None and r[1] is None and r[2] is not None)

lg2 = LoopGuard(max_exact=99, max_target=3)  # disable exact, test target-touch
# touch the SAME target via DIFFERENT methods/args -> should fire on the 4th touch
touches = [
    lg2.check("read_file", {"path": "y"}),
    lg2.check("run_python", {"path": "y"}),
    lg2.check("list_dir", {"path": "y"}),   # different tools, same target 'y'
    lg2.check("read_file", {"path": "y"}),
]
check("target-touch fires regardless of method (4th touch of 'y')", touches[3] is not None)
check("finish is never blocked", lg2.check("finish", {"summary": "done"}) is None)

# --- spend: cost extraction (BYOK falls back to upstream_inference_cost) ---
def fake_resp(usage_dict):
    return SimpleNamespace(usage=SimpleNamespace(model_dump=lambda: usage_dict))

byok = {"cost": 0, "is_byok": True, "cost_details": {"upstream_inference_cost": 4.5e-06}}
nonbyok = {"cost": 0.0012, "cost_details": {}}
check("extract_cost: BYOK uses upstream_inference_cost", extract_cost(fake_resp(byok)) == 4.5e-06)
check("extract_cost: non-BYOK uses cost", extract_cost(fake_resp(nonbyok)) == 0.0012)
check("extract_cost: missing usage -> 0.0", extract_cost(SimpleNamespace(usage=None)) == 0.0)

# --- per-worker isolation ---
w1 = Sandbox(os.path.join(base, "worker1", "ws"))
w2 = Sandbox(os.path.join(base, "worker2", "ws"))
w1.write_file("shared_name.txt", "from-worker-1")
w2.write_file("shared_name.txt", "from-worker-2")
check("two workers, same filename, no collision",
      w1.read_file("shared_name.txt") == "from-worker-1"
      and w2.read_file("shared_name.txt") == "from-worker-2")
check("worker workspaces are distinct dirs", w1.workspace != w2.workspace)

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
