"""Spend tracking (§8 secondary guard).

VERIFIED 2026-06-30: OpenRouter's account credits meter LAGS, so we do NOT poll it as the spend
signal. Instead we sum the per-response `usage.cost` that OpenRouter returns inline when the request
sets `extra_body={"usage": {"include": True}}`. This is the tightest real-time figure available.

This is the SECONDARY guard. The PRIMARY budget guard is deterministic per-worker iteration caps
(bounds spend BEFORE it happens) — see worker.py / harness max_steps.
"""


def extract_cost(resp) -> float:
    """Pull the USD cost out of an OpenAI-SDK chat-completion response from OpenRouter.

    OpenRouter puts `cost` (and `cost_details.upstream_inference_cost`) on the usage object as
    extra fields. Robust to missing fields / providers that omit cost -> returns 0.0.
    """
    try:
        u = getattr(resp, "usage", None)
        if u is None:
            return 0.0
        d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
        # `cost` is OpenRouter's charge; it is 0 on BYOK accounts (is_byok=true), where the real
        # money is the provider charge under cost_details.upstream_inference_cost. Fall back on any
        # falsy cost so BYOK spend is still counted.
        cost = d.get("cost") or 0.0
        if not cost:
            cost = (d.get("cost_details") or {}).get("upstream_inference_cost") or 0.0
        return float(cost or 0.0)
    except Exception:
        return 0.0


class SpendTracker:
    """Accumulates per-response cost across one or many agents/workers (shared pool)."""

    def __init__(self):
        self.total = 0.0
        self.calls = 0

    def add_response(self, resp) -> float:
        c = extract_cost(resp)
        self.total += c
        self.calls += 1
        return c
