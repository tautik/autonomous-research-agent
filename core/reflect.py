"""Cross-run learning glue: start every run WARM from prior findings, and write each run's outcome BACK
so learning compounds (the agent stops re-discovering known walls and spends effort on new levers).

- memory_preamble(task_id): assemble prior episodic findings + the distilled knowledge-state into a
  preamble prepended to the goal. Deterministic (file-based), so it's unit-testable with no LLM.
- record_run(...): after a run, append an episodic 'run' record (always), then best-effort distill the
  final summary into the semantic knowledge-state (best_result / ruled_out / open_gaps). Degrades cleanly
  with no API key.
"""
import json
import os
import re

from core.experience import Experience
from core.knowledge import Knowledge


def memory_preamble(task_id, exp_path=None, k_dir=None):
    """Build the 'what prior runs learned' preamble for task_id. Empty string if nothing is stored yet."""
    exp = Experience(path=exp_path, task=task_id) if exp_path else Experience(task=task_id)
    s = exp.summary()
    parts = []
    if s.get("prior_runs"):
        lines = [f"- prior runs: {s['prior_runs']}"]
        for name, val in list((s.get("measured") or {}).items())[:12]:
            lines.append(f"- measured `{name}` = {val}")
        for r in exp.records(kind="failure")[:6]:
            why = r.get("why")
            lines.append(f"- ruled-out: {r.get('what')}" + (f" — {why}" if why else ""))
        parts.append("## What prior runs found (episodic)\n" + "\n".join(lines))
    k = Knowledge(task_id, dir=k_dir).render() if k_dir else Knowledge(task_id).render()
    if k and "no prior knowledge" not in k.lower():
        parts.append("## Distilled current-truth knowledge-state (semantic)\n" + k)
    if not parts:
        return ""
    return ("# MEMORY FROM PRIOR RUNS — start warm, but a recalled number is a HYPOTHESIS: re-measure "
            "before trusting it, and don't re-hit a wall prior runs already found.\n\n" + "\n\n".join(parts)
            + "\n\n---\n")


DISTILL_SYSTEM = (
    "Distill a research run's final report into durable knowledge for future runs. Return STRICT JSON:\n"
    '{"best_result": {"value": <number or null>, "note": "<short>"}, '
    '"ruled_out": ["<dead-ends/walls this run established>"], '
    '"open_gaps": ["<what is still open / the remaining lever>"]}\n'
    "Only include facts the report actually supports. Be terse."
)


def record_run(task_id, run_id, summary, verdict=None, exp_path=None, k_dir=None, call_fn=None):
    """Write this run's outcome to memory. Always writes the episodic record; best-effort distills to
    the knowledge-state. Returns the distilled dict (or None)."""
    exp = Experience(path=exp_path, task=task_id) if exp_path else Experience(task=task_id)
    exp.append(run_id, "run", note=(summary or "")[:1500],
               verdict=(verdict or {}).get("verdict") if isinstance(verdict, dict) else verdict)
    if call_fn is None and not os.environ.get("OPENROUTER_API_KEY"):
        return None
    try:
        cf = call_fn or _default_call
        raw = cf(DISTILL_SYSTEM, (summary or "")[:4500])
        d = json.loads(_extract_json(raw))
        k = Knowledge(task_id, dir=k_dir) if k_dir else Knowledge(task_id)
        br = d.get("best_result") or {}
        if br.get("value") is not None:
            k.set_best_result(br["value"], note=br.get("note", ""), provenance=f"run {run_id}")
        for r in (d.get("ruled_out") or [])[:8]:
            k.add_ruled_out(str(r))
        for g in (d.get("open_gaps") or [])[:8]:
            k.add_open_gap(str(g))
        return d
    except Exception:
        return None


def _default_call(system, user):
    import openai
    client = openai.OpenAI(base_url="https://openrouter.ai/api/v1",
                           api_key=os.environ["OPENROUTER_API_KEY"])
    r = client.chat.completions.create(
        model=os.environ.get("VERIFIER_MODEL", "anthropic/claude-sonnet-4.6"), temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices[0].message.content


def _extract_json(s):
    m = re.search(r"\{.*\}", s or "", re.DOTALL)
    return m.group(0) if m else (s or "")
