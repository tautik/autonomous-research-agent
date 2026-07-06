"""Layer 4 — STOP LOGIC. Never trust an agent's "done"; maker != checker, DIFFERENT family.

HARD STOPS (deterministic, agent CANNOT override): budget cap, max rounds, max wall-clock, loop-guard.
GOAL STOP: a verifiable condition vs INNER-VAL — plateaued beyond a noise margin, or target beaten.
The plateau/target detection is deterministic; a SEPARATE-FAMILY verifier (Haiku, vs the gpt-5-mini
planner) independently confirms before we act on it. All stop logic lives at OUR layer — we never fork
OpenEvolve's controller.
"""
import json
import os
import time

import openai

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def _provider(model):
    return (model or "").split("/", 1)[0].lower()


class StopController:
    """Deterministic stops. best_inner_history = best-inner-val-so-far recorded once per round."""

    def __init__(self, *, max_rounds, max_wall_clock_s, budget_cap, noise_margin,
                 plateau_rounds=3, target=None, started_at=None):
        self.max_rounds = max_rounds
        self.max_wall_clock_s = max_wall_clock_s
        self.budget_cap = budget_cap
        self.noise_margin = noise_margin
        self.plateau_rounds = plateau_rounds
        self.target = target
        self.started_at = started_at if started_at is not None else time.time()

    def hard_stop(self, round_n, spend, loopguard_tripped=False):
        """Return a reason string if a non-overridable hard stop fires, else None."""
        if spend > self.budget_cap:
            return f"budget cap exceeded (${spend:.4f} > ${self.budget_cap})"
        if round_n >= self.max_rounds:
            return f"max rounds reached ({round_n} >= {self.max_rounds})"
        if (time.time() - self.started_at) >= self.max_wall_clock_s:
            return "max wall-clock reached"
        if loopguard_tripped:
            return "loop-guard tripped"
        return None

    def plateaued(self, best_inner_history):
        """True if best inner-val hasn't improved beyond the noise margin for plateau_rounds rounds."""
        h = list(best_inner_history)
        if len(h) <= self.plateau_rounds:
            return False
        return (h[-1] - h[-1 - self.plateau_rounds]) < self.noise_margin

    def target_beaten(self, best_inner):
        return self.target is not None and best_inner is not None and best_inner >= self.target


class Verifier:
    """SEPARATE-family goal-stop confirmation. Refuses to be the same family as the planner."""

    def __init__(self, model="anthropic/claude-sonnet-4.6", planner_model="openai/gpt-5-mini"):
        if _provider(model) == _provider(planner_model):
            raise ValueError(f"verifier ({model}) must be a DIFFERENT family than planner "
                             f"({planner_model}) — maker != checker (§4)")
        self.model = model
        self.planner_model = planner_model

    def confirm_stop(self, best_inner_history, noise_margin, claim, target=None):
        """Independently judge whether to stop. Returns {stop, real, reason}. Falls back to a
        deterministic verdict if no API key is available (so the loop never hangs on the verifier)."""
        det_plateau = (len(best_inner_history) > 3 and
                       (best_inner_history[-1] - best_inner_history[-4]) < noise_margin)
        if not os.environ.get("OPENROUTER_API_KEY"):
            return {"stop": bool(det_plateau), "real": None, "reason": "deterministic fallback (no key)"}
        client = openai.OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url=OPENROUTER_BASE)
        prompt = (
            "You are an INDEPENDENT verifier (a different model family from the planner). Decide whether "
            "an autonomous optimization run should STOP. You are given the best inner-validation score "
            "per round and the noise margin on that metric. Stop only if progress has genuinely "
            "plateaued BEYOND the noise margin, or the target is beaten. Be skeptical of claimed gains "
            "within noise.\n"
            f"best_inner_per_round = {list(best_inner_history)}\n"
            f"noise_margin = {noise_margin}\n"
            f"target = {target}\n"
            f"planner_claim = {claim!r}\n"
            'Reply with ONLY JSON: {"stop": bool, "real": bool, "reason": "..."}')
        try:
            r = client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}],
                temperature=0, extra_body={"usage": {"include": True}})
            txt = r.choices[0].message.content.strip()
            txt = txt[txt.find("{"): txt.rfind("}") + 1]
            v = json.loads(txt)
            return {"stop": bool(v.get("stop")), "real": v.get("real"), "reason": v.get("reason", "")}
        except Exception as e:
            return {"stop": bool(det_plateau), "real": None, "reason": f"verifier error, deterministic fallback: {e}"}
