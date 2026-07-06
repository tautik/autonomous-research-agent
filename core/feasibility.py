"""PRE-SPEND FEASIBILITY GATE + WINNABILITY CLASSIFIER — the upgrade that would have ended the MatBench
campaign at round 0 for ~$0 instead of after a day of GPU.

The recurring failure: the agent picks a target ("beat CPS 0.907"), then burns GPU discovering — the hard
way — that the binding term is un-improvable under its constraints. The fix is to reason about the CEILING
before spending: decompose the composite metric into weighted components, attach each component's REACHABLE
value (the best we can actually hit) and whether it's MOVABLE (can inference-time work change it), then:
  - compute the achievable ceiling and compare to the target,
  - identify the BINDING lever by weight x headroom (not raw gap),
  - classify the task "inference-method board" (winnable — the binding lever is movable) vs
    "model-quality wall" (unwinnable inference-only — the binding lever is frozen).

Generic over any weighted composite score (CPS here, but also any 0.5*a+0.4*b+... leaderboard metric).
A component's `reachable_norm` is its best achievable value already normalized to [0,1] and on the same
scale as the target/score. `movable` = can our allowed actions (inference/search/ensembling, NO training)
change this component. `floor_reason` documents why the reachable value is what it is (for the diagnosis).
"""


def _norm(components):
    tot = sum(c["weight"] for c in components) or 1.0
    return tot


def weighted_ceiling(components):
    """Best achievable composite score given each component's reachable_norm (weighted mean)."""
    tot = _norm(components)
    return sum(c["weight"] * c["reachable_norm"] for c in components) / tot


def _headroom(c):
    return c["weight"] * (1.0 - c["reachable_norm"])


def binding_lever(components):
    """The component that most limits the score = max weight x headroom (headroom = 1 - reachable_norm)."""
    return max(components, key=_headroom)


def _frozen_fixed_ceiling(components):
    """Composite score if every FROZEN component were perfect (1.0) while movable ones stay at their
    reachable best. If this still can't reach the target, the limiter is a MOVABLE lever, not model quality."""
    tot = _norm(components)
    return sum(c["weight"] * (1.0 if not c.get("movable", True) else c["reachable_norm"])
               for c in components) / tot


def feasibility_gate(components, target, *, note=""):
    """Decide, BEFORE spending, whether `target` is reachable. `reachable_norm` is each component's HONEST
    best under our constraints (already its realistic ceiling — a movable lever that's label-noise-capped
    at 0.935 has reachable_norm 0.935, NOT 1.0). So the achievable score IS the weighted ceiling. Returns:
      feasible : ceiling >= target (the honest best meets the target)
      ceiling  : best achievable composite score
      gap      : target - ceiling (>0 means short)
      binding  : the limiting component (max weight x headroom) + whether it's movable + why it's floored
      binding_frozen : is the limiter a FROZEN (model-quality) wall? -> if so, no inference-time path
      verdict  : one-line human summary
    """
    for c in components:                       # validate
        for k in ("name", "weight", "reachable_norm"):
            if k not in c:
                raise ValueError(f"component missing '{k}': {c}")
        c.setdefault("movable", True)
        c.setdefault("basis", "assumed")       # provenance of reachable_norm/movable: measured|published|assumed
    # ANTI-GARBAGE-IN: a gate verdict is only as trustworthy as its inputs. Flag components whose
    # reachable_norm/movable are ASSUMED or merely PUBLISHED (not first-party measured) — the verdict must
    # not be treated as decisive until the load-bearing ones are measured. (This addresses the critique that
    # the gate just echoes the operator's priors: `movable=False` for kappa was an assumption, not a fact.)
    weak = [c["name"] for c in components if c.get("basis") in ("assumed", "published")]
    ceiling = weighted_ceiling(components)
    feasible = ceiling >= target
    frozen = [c for c in components if not c["movable"]]
    # would perfecting the FROZEN (model-quality) components reach the target?
    frozen_is_blocker = bool(frozen) and (_frozen_fixed_ceiling(components) >= target)
    if not feasible and frozen_is_blocker:
        # the wall is model-quality: the most important frozen term is the binding lever
        b = max(frozen, key=lambda c: c["weight"])
    elif not feasible:
        # even perfect frozen terms fall short -> a MOVABLE lever is the limiter (push it)
        movable = [c for c in components if c["movable"]] or components
        b = max(movable, key=_headroom)
    else:
        b = binding_lever(components)
    binding_frozen = (not feasible) and frozen_is_blocker
    if feasible:
        verdict = f"FEASIBLE: best achievable {ceiling:.4f} >= target {target:.4f}."
    elif binding_frozen:
        verdict = (f"INFEASIBLE: best achievable {ceiling:.4f} < target {target:.4f}, and the binding wall "
                   f"'{b['name']}' is FROZEN (model-quality — no inference-time lever). Do NOT spend to "
                   f"confirm; certify the negative.")
    else:
        verdict = (f"INFEASIBLE at current estimates ({ceiling:.4f} < {target:.4f}), BUT the limiter "
                   f"'{b['name']}' is MOVABLE — the win hinges on beating its assumed best "
                   f"({b['reachable_norm']:.3f}); re-examine that estimate before committing spend.")
    # if the BINDING lever's movable/reachable is not first-party measured, the verdict is provisional
    provisional = b.get("basis", "assumed") in ("assumed", "published")
    if provisional:
        verdict += (f" ⚠ PROVISIONAL: binding lever '{b['name']}' basis is '{b.get('basis')}', not measured — "
                    f"MEASURE it first-party before trusting this verdict (esp. before certifying a negative).")
    return {"feasible": feasible, "ceiling": round(ceiling, 4),
            "gap": round(target - ceiling, 4), "target": target,
            "binding_frozen": binding_frozen, "provisional": provisional,
            "unmeasured_components": weak,
            "binding": {"name": b["name"], "movable": b["movable"], "basis": b.get("basis", "assumed"),
                        "reachable_norm": round(b["reachable_norm"], 4),
                        "headroom": round(_headroom(b), 4),
                        "floor_reason": b.get("floor_reason", "")},
            "verdict": verdict + (f" [{note}]" if note else "")}


def classify_winnability(components, target):
    """Tag the task: 'model-quality wall' (INFEASIBLE and the binding lever is FROZEN — no inference-time
    path; stop) vs 'inference-method board' (feasible now, or infeasible but the binding lever is MOVABLE
    so inference-time effort could plausibly close the gap). Guides whether to commit compute at all."""
    g = feasibility_gate(components, target)
    b = g["binding"]
    if g["binding_frozen"]:
        kind = "model-quality wall"
        why = (f"binding lever '{b['name']}' is FROZEN (model-quality) and best achievable {g['ceiling']} "
               f"< target {target}; unreachable inference-only.")
    else:
        kind = "inference-method board"
        why = (f"binding lever '{b['name']}' is movable" if not g["feasible"]
               else f"target already reachable ({g['ceiling']} >= {target})") + \
              "; inference-time effort is the deciding factor."
    return {"kind": kind, "winnable_inference_only": kind == "inference-method board",
            "binding_lever": b["name"], "why": why, "gate": g}
