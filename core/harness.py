"""Layer 0 — HARNESS. The per-worker tool loop.

LIFTED from the prior tool_agent.py (it works, not re-derived): the tool loop, sandboxed code
execution, workspace confinement, max_steps, transcript logging, model-agnostic tool protocol.

REBUILT/ADDED here:
  - PER-WORKER INSTANCING: each Agent owns its workspace, transcript, results, loop-guard. Nothing is
    module-global, so parallel workers cannot collide.
  - SPEND via per-response usage.cost (meter lags — see spend.py), shareable across workers.
  - LOOP-GUARD v1 + a reflect-nudge that does NOT name a specific tool (§4 Spike-B lesson).

The AGENT brain is a config knob: pass model=, or set AGENT_MODEL, else the cheap default.
Run the toy test:  uv run python -m core.harness
"""
import json
import os
import time

import openai
from dotenv import load_dotenv

from core.loop_guard import LoopGuard
from core.sandbox import Sandbox
from core.spend import SpendTracker
from core.tools import Tool, fs_tools

load_dotenv()
DEFAULT_MODEL = "google/gemini-3.1-flash-lite"
OPENROUTER_BASE = "https://openrouter.ai/api/v1"

SYSTEM = ("You are a tool-using agent. Use the provided tools to accomplish the goal. Make forward "
          "progress every step: do NOT repeat an action whose result you already have — choose a "
          "different action, or call finish when the goal is met.")

# reflect-nudge: deliberately does NOT name a tool (Spike-B / U23 lesson — naming it would hand-feed)
NUDGE = ("You appear to be looping. Reconsider your WHOLE approach — including capabilities you have "
         "not yet used — and take a DIFFERENT action that moves toward the goal, or call finish if "
         "the goal is met.")


class Agent:
    """One isolated agent instance: own workspace, transcript, results, loop-guard, spend.

    Parallel-safe. This is the per-worker unit the planner will instantiate many of.
    """

    def __init__(self, workspace, transcript_path, model=None, spend=None, loop_guard=None):
        self.sandbox = Sandbox(workspace)
        self.transcript_path = transcript_path
        self.model = model or os.environ.get("AGENT_MODEL") or DEFAULT_MODEL
        self.spend = spend if spend is not None else SpendTracker()
        self.loop_guard = loop_guard if loop_guard is not None else LoopGuard()
        self.results = []
        os.makedirs(os.path.dirname(os.path.realpath(transcript_path)), exist_ok=True)

    def _starter_tools(self):
        def record_result(metric, note=""):
            self.results.append({"metric": metric, "note": note})
            return f"recorded: {metric} ({note})"

        return fs_tools(self.sandbox) + [
            Tool("record_result", "Record a result/metric the agent wants to remember.",
                 {"type": "object", "properties": {"metric": {"type": "string"}, "note": {"type": "string"}},
                  "required": ["metric"]}, record_result),
            Tool("finish", "Call when the goal is complete, with a short summary.",
                 {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
                 lambda summary="": f"DONE: {summary}"),
        ]

    def run(self, goal, tools=None, max_steps=12, budget_cap=2.0, step_hook=None, system=None):
        """Bounded by max_steps (deterministic iteration cap) AND budget_cap (USD spend-since-start).

        step_hook(step, tool_counts) -> Optional[str]: called before each model turn; a returned
        string is injected as a user message (the generic 'you're stuck — reconsider your whole
        approach' reflect-nudge; the hook owns when to fire and must return None once done)."""
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("OPENROUTER_API_KEY not set (source .env)")
        tools = tools or self._starter_tools()
        by_name = {t.name: t for t in tools}
        specs = [t.spec() for t in tools]
        client = openai.OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url=OPENROUTER_BASE)

        log = open(self.transcript_path, "w")

        def rec(o):
            log.write(json.dumps(o) + "\n")
            log.flush()

        rec({"role": "goal", "content": goal, "model": self.model, "workspace": self.sandbox.workspace})
        messages = [{"role": "system", "content": system or SYSTEM}, {"role": "user", "content": goal}]
        start_spend = self.spend.total
        aborted = None
        tool_counts = {}
        no_tool_turns = 0

        for step in range(max_steps):
            if self.spend.total - start_spend > budget_cap:
                aborted = "budget"
                rec({"role": "abort", "reason": "budget", "spent": self.spend.total - start_spend})
                break
            if step_hook is not None:
                nudge = step_hook(step, dict(tool_counts))
                if nudge:
                    messages.append({"role": "user", "content": nudge})
                    rec({"role": "nudge", "step": step, "content": nudge})
            # retry on TRANSIENT API errors (connection blips, rate limits, 5xx) so a network hiccup
            # doesn't kill a long run; exponential backoff, then re-raise if it truly won't recover.
            for _attempt in range(5):
                try:
                    resp = client.chat.completions.create(
                        model=self.model, messages=messages, tools=specs, temperature=0.2,
                        extra_body={"usage": {"include": True}})
                    break
                except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError,
                        openai.APITimeoutError) as e:
                    if _attempt == 4:
                        raise
                    rec({"role": "retry", "step": step, "attempt": _attempt + 1, "error": str(e)[:200]})
                    time.sleep(2 ** _attempt)          # 1s, 2s, 4s, 8s
            self.spend.add_response(resp)
            msg = resp.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            tcs = msg.tool_calls or []
            rec({"role": "assistant", "content": msg.content, "step": step,
                 "tool_calls": [{"name": tc.function.name, "args": tc.function.arguments} for tc in tcs],
                 "spend": round(self.spend.total - start_spend, 6)})
            if not tcs:
                # A reasoning planner may narrate a plan in prose between actions. Don't treat that
                # as 'done' — prompt it to act or finish. Stop only if it persists (no real progress).
                no_tool_turns += 1
                if no_tool_turns >= 2:
                    rec({"role": "stop", "reason": "no tool call (x2)"})
                    break
                messages.append({"role": "user", "content":
                                 "You did not call any tool. Take your next concrete action by calling "
                                 "a tool now, or call finish if the goal is complete."})
                rec({"role": "continue", "step": step})
                continue
            no_tool_turns = 0
            done = False
            for tc in tcs:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    args = {}
                tool_counts[name] = tool_counts.get(name, 0) + 1
                block = self.loop_guard.check(name, args)
                if block:
                    out = NUDGE
                    rec({"role": "loopguard", "name": name, "args": args, "reason": block})
                else:
                    try:
                        out = by_name[name].run(**args) if name in by_name else f"unknown tool: {name}"
                    except Exception as e:
                        out = f"ERROR: {e}"
                    rec({"role": "tool", "name": name, "args": args, "output": str(out)[:2000]})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(out)})
                if name == "finish" and not str(out).startswith("REFEREE_VETO"):
                    done = True          # a finish handler may VETO its own completion (referee gate)
            if done:
                break

        log.close()
        return {"results": list(self.results), "cost": self.spend.total - start_spend,
                "aborted": aborted, "transcript": self.transcript_path}


if __name__ == "__main__":
    # Toy test: write_file -> run_python -> record_result -> finish, in an isolated workspace.
    import tempfile
    base = tempfile.mkdtemp(prefix="auto_agent_toy_")
    a = Agent(workspace=os.path.join(base, "workspace"),
              transcript_path=os.path.join(base, "toy.jsonl"))
    goal = ("Write a python script that computes the mean of [2, 4, 6] and prints it, run it, then "
            "record the resulting mean as a result. Then finish.")
    out = a.run(goal, max_steps=10, budget_cap=1.0)
    print("RESULT:", json.dumps(out, indent=2))
    print("SPEND calls:", a.spend.calls, "total $", round(a.spend.total, 6))
