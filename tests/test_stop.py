"""Layer 4 test: deterministic hard stops + plateau/target + separate-family verifier guard.

Deterministic parts need no network. One cheap live Haiku confirm runs if a key is present.
Run:  set -a; source .env; set +a; uv run python tests/test_stop.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.stop import StopController, Verifier

results = []


def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {extra}")


sc = StopController(max_rounds=5, max_wall_clock_s=3600, budget_cap=3.0, noise_margin=0.02,
                    plateau_rounds=3, target=0.517)

# --- hard stops (deterministic, non-overridable) ---
check("no stop under limits", sc.hard_stop(round_n=1, spend=0.5) is None)
check("budget hard-stop fires", sc.hard_stop(round_n=1, spend=3.5) is not None)
check("max-rounds hard-stop fires", sc.hard_stop(round_n=5, spend=0.5) is not None)
check("loop-guard hard-stop fires", sc.hard_stop(round_n=1, spend=0.5, loopguard_tripped=True) is not None)
sc_past = StopController(max_rounds=5, max_wall_clock_s=0.0, budget_cap=3.0, noise_margin=0.02,
                         started_at=time.time() - 10)
check("wall-clock hard-stop fires", sc_past.hard_stop(round_n=1, spend=0.0) is not None)

# --- plateau (improvement over last plateau_rounds < noise) ---
check("plateau false while still climbing", not sc.plateaued([0.40, 0.43, 0.46, 0.49]))
check("plateau true after flat rounds", sc.plateaued([0.46, 0.470, 0.471, 0.4715, 0.4716]))
check("plateau false with too little history", not sc.plateaued([0.46, 0.47]))

# --- target ---
check("target_beaten true at/above target", sc.target_beaten(0.52))
check("target_beaten false below target", not sc.target_beaten(0.50))

# --- verifier: must be a different family than the planner ---
same_family = False
try:
    Verifier(model="openai/gpt-5", planner_model="openai/gpt-5-mini")
except ValueError:
    same_family = True
check("verifier rejects same-family planner/checker", same_family)
v = Verifier(model="anthropic/claude-haiku-4.5", planner_model="openai/gpt-5-mini")
check("verifier accepts different family", v.model.startswith("anthropic/"))

# --- one cheap live confirm (only if key present) ---
if os.environ.get("OPENROUTER_API_KEY"):
    verdict = v.confirm_stop([0.46, 0.470, 0.471, 0.4715, 0.4716], noise_margin=0.02,
                             claim="best inner-val plateaued for 3 rounds", target=0.517)
    check("verifier returns a structured verdict", isinstance(verdict, dict) and "stop" in verdict, str(verdict))
else:
    print("[skip] live verifier confirm (no OPENROUTER_API_KEY)")

print(f"\n{sum(c for _, c in results)}/{len(results)} checks passed")
sys.exit(0 if all(c for _, c in results) else 1)
