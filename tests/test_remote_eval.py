"""Provisioned Remote Evaluator plumbing test: detached submit + streamed progress + result + cache-hit.
Needs Modal creds. Run: set -a; source .env; set +a; uv run python tests/test_remote_eval.py"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.remote_eval import RemoteEvaluator

re = RemoteEvaluator("matbench/remote_eval_demo.py", "remote-eval-demo")
tag = str(int(time.time()))
re.submit("demo_job", job_id=f"a{tag}", tag=tag, x=2.0); a = re.wait(f"a{tag}", poll=4, timeout=300)
re.submit("demo_job", job_id=f"b{tag}", tag=tag, x=2.0); b = re.wait(f"b{tag}", poll=4, timeout=120)
ok = (a["status"] == "complete" and a["result"]["result"] == 20.0 and not a["result"]["cached"]
      and b["status"] == "complete" and b["result"] and b["result"]["cached"])
print("A:", a["status"], a["result"], "| B:", b["status"], b["result"])
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
