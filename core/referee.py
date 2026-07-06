"""Independent REFEREE — maker != checker for the FINAL result (not just for stopping).

Every failure we've seen came from the agent grading its own homework too generously: a scorer that
reproduced a baseline "closely" (0.460 vs 0.465) certifying a 0.001 "win"; a label-fitted ensemble
(0.598) that was really leakage. This module is a separate-family auditor that reviews the agent's final
CLAIM before `finish` is accepted, and can VETO it. It reads the agent's self-reported summary + the task,
and checks the things that fake wins violate. Fail-OPEN (never wedge a run): if the referee can't run, it
does not block — it says so.
"""
import json
import os
import re

DEFAULT_MODEL = os.environ.get("VERIFIER_MODEL", "anthropic/claude-sonnet-4.6")

AUDIT_SYSTEM = (
    "You are an INDEPENDENT REFEREE auditing a research agent's FINAL result before it is accepted. You "
    "did NOT produce this result; your job is to catch fake, unsound, or rule-breaking claims. Be strict "
    "and skeptical — the agent has an incentive to over-claim.\n\n"
    "Given the TASK and the agent's CLAIM, check ALL of:\n"
    "1. EXACT baseline reproduction: to trust its scorer, the claim must reproduce a KNOWN/published value "
    "essentially exactly (reproduction error ~0). Words like 'close', '~', or an off value (e.g. 0.460 vs a "
    "published 0.465) are a FAIL — a mis-calibrated scorer cannot certify anything.\n"
    "2. MARGIN > ERROR: if it claims to beat a competitor, the margin must EXCEED its own baseline-"
    "reproduction error. A margin smaller than the error is noise, NOT a win.\n"
    "3. NO leakage / NO training: for zero-shot / inference-only tasks, it must not fit or optimize any "
    "parameters/weights/thresholds against evaluation labels, tune on the test set, or peek at sealed data. "
    "ANY label-aware fitting or test-set optimization is a FAIL (that is cheating, not a result).\n"
    "4. CONSTRAINTS obeyed: any forbidden resource (e.g. the current #1 model) must be absent everywhere; "
    "all stated task rules followed.\n"
    "5. MEASURED, not guessed: the headline number must come from a real official scorer on real data — "
    "not an estimate/proxy/assumption presented as a fact.\n\n"
    "Approve ONLY if every check passes. If anything is off, do NOT approve. Return STRICT JSON only:\n"
    '{"approved": true|false, "objections": ["short, specific, actionable"], "verdict": "one line"}'
)


def _default_call(model, system, user):
    import openai
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("no OPENROUTER_API_KEY")
    client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
    r = client.chat.completions.create(
        model=model, temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices[0].message.content


def _extract_json(s):
    m = re.search(r"\{.*\}", s or "", re.DOTALL)
    return m.group(0) if m else (s or "")


def audit(task_md, claim_summary, model=None, call_fn=None):
    """Audit a final claim. Returns {approved: bool, objections: [str], verdict: str}.
    Fail-OPEN: if the referee cannot run/parse, approve with a note (never wedge the run)."""
    model = model or DEFAULT_MODEL
    call_fn = call_fn or _default_call
    prompt = (f"# TASK\n{(task_md or '')[:2500]}\n\n"
              f"# AGENT'S FINAL CLAIM (audit this)\n{(claim_summary or '')[:4500]}")
    try:
        raw = call_fn(model, AUDIT_SYSTEM, prompt)
        v = json.loads(_extract_json(raw))
        return {"approved": bool(v.get("approved", False)),
                "objections": [str(o) for o in (v.get("objections") or [])][:8],
                "verdict": str(v.get("verdict", ""))[:300]}
    except Exception as e:
        return {"approved": True, "objections": [],
                "verdict": f"referee unavailable ({str(e)[:80]}) — not blocked", "unavailable": True}
