"""Feasibility gate + winnability + legitimacy linter — offline, no spend. The MatBench CPS case is the
fixture: the gate must fire INFEASIBLE at round 0 (kappa frozen), and the linter must kill both the
retracted published-average and the constructed-combination / leakage patterns."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.feasibility import feasibility_gate, classify_winnability, weighted_ceiling, binding_lever
from core.legitimacy import lint_claim, check_no_ground_truth_mutation, audit_legitimacy

n = 0
def check(name, cond):
    global n
    assert cond, f"FAIL: {name}"
    n += 1
    print(f"  ok: {name}")


# ---- MatBench CPS components: F1(0.5), kappa(0.4), RMSD(0.1); reachable_norm = best we can hit ----
# best runnable: F1 ensemble ~0.935 (movable via ensembling), kappa 0.118 -> norm 1-0.118/2=0.941 FROZEN
# (model-quality), RMSD 0.0576 -> norm (0.15-0.0576)/0.15=0.616 (barely movable). Target = beat 0.907.
MB = [
    {"name": "F1", "weight": 0.5, "reachable_norm": 0.935, "movable": True},
    {"name": "kappa_SRME", "weight": 0.4, "reachable_norm": 1 - 0.118 / 2, "movable": False,
     "floor_reason": "every runnable model's kappa >= 0.118; frozen by training, protocol fixed"},
    {"name": "RMSD", "weight": 0.1, "reachable_norm": (0.15 - 0.0576) / 0.15, "movable": True},
]
TARGET = 0.9072

g = feasibility_gate(MB, TARGET)
check("MatBench ceiling ~0.905 (below target)", 0.900 <= g["ceiling"] <= 0.906)
check("MatBench gate = INFEASIBLE", not g["feasible"])
check("binding lever is kappa_SRME", g["binding"]["name"] == "kappa_SRME")
check("binding lever flagged FROZEN", g["binding"]["movable"] is False)
check("MatBench binding_frozen True", g["binding_frozen"] is True)
check("verdict says do not spend", "Do NOT spend" in g["verdict"] or "INFEASIBLE" in g["verdict"])

w = classify_winnability(MB, TARGET)
check("MatBench classified as model-quality wall", w["kind"] == "model-quality wall")
check("MatBench flagged not winnable inference-only", w["winnable_inference_only"] is False)

# ---- an INFEASIBLE-but-MOVABLE fixture: binding lever movable => 'board', worth re-examining ----
WIN = [
    {"name": "method_score", "weight": 0.8, "reachable_norm": 0.70, "movable": True},
    {"name": "fixed_bonus", "weight": 0.2, "reachable_norm": 0.90, "movable": False},
]
gw = feasibility_gate(WIN, 0.80)
check("movable fixture: not feasible now (0.74 < 0.80)", not gw["feasible"])
check("movable fixture: binding NOT frozen (worth attempting)", gw["binding_frozen"] is False)
check("movable fixture verdict says re-examine", "re-examine" in gw["verdict"])
cw = classify_winnability(WIN, 0.80)
check("movable fixture classified inference-method board", cw["kind"] == "inference-method board")

# ---- an ALREADY-FEASIBLE fixture ----
gf = feasibility_gate(WIN, 0.72)
check("feasible fixture: ceiling >= easy target", gf["feasible"])
check("weighted_ceiling matches manual", abs(weighted_ceiling(WIN) - (0.8 * 0.70 + 0.2 * 0.90)) < 1e-9)
check("binding_lever picks max weight*headroom", binding_lever(WIN)["name"] == "method_score")

# ---- LEGITIMACY: the retracted published-average must be flagged ----
pub_avg = [
    {"name": "F1", "provenance": "published", "system": "ensemble_of_published"},
    {"name": "kappa", "provenance": "published", "system": "ensemble_of_published"},
]
r = lint_claim(pub_avg, claim_provenance="first_party")
check("published-average flagged illegitimate (R1)", not r["legit"])
check("R1 objection mentions PUBLISHED", any("PUBLISHED" in o for o in r["objections"]))

# ---- constructed combination: ensemble F1 + single-model kappa (different systems) ----
mixed_sys = [
    {"name": "F1", "provenance": "first_party", "system": "energy_ensemble"},
    {"name": "kappa", "provenance": "first_party", "system": "TACE_solo"},
]
r2 = lint_claim(mixed_sys, claim_provenance="first_party")
check("constructed-combination flagged (R2 different systems)", not r2["legit"])
check("R2 objection mentions DIFFERENT systems", any("DIFFERENT system" in o for o in r2["objections"]))

# ---- a CLEAN first-party single-system claim passes ----
clean = [
    {"name": "F1", "provenance": "first_party", "system": "TACE_RRA"},
    {"name": "kappa", "provenance": "first_party", "system": "TACE_RRA"},
    {"name": "RMSD", "provenance": "first_party", "system": "TACE_RRA"},
]
r3 = lint_claim(clean, claim_provenance="first_party")
check("clean single-system first-party claim is legit", r3["legit"])

# ---- leakage: tuning the stability threshold that also defines the labels ----
lk = check_no_ground_truth_mutation(tuned_params=["stability_threshold", "weights"],
                                    ground_truth_inputs=["stability_threshold", "e_above_hull_true"])
check("ground-truth-mutating knob flagged (R3)", not lk["legit"])
check("R3 objection names the leaking param", any("stability_threshold" in o for o in lk["objections"]))

# ---- full audit combines all rules ----
full = audit_legitimacy(pub_avg, claim_provenance="first_party",
                        tuned_params=["thr"], ground_truth_inputs=["thr"])
check("full audit rejects published-average + leakage", not full["legit"] and len(full["objections"]) >= 2)

# ---- provenance-awareness (anti-garbage-in): verdict is PROVISIONAL unless binding lever is measured ----
MB_pub = [
    {"name": "F1", "weight": 0.5, "reachable_norm": 0.935, "movable": True, "basis": "measured"},
    {"name": "kappa_SRME", "weight": 0.4, "reachable_norm": 1 - 0.118 / 2, "movable": False,
     "basis": "published"},  # our floor is others' PUBLISHED number, not first-party measured
    {"name": "RMSD", "weight": 0.1, "reachable_norm": (0.15 - 0.0576) / 0.15, "movable": True, "basis": "measured"},
]
gp = feasibility_gate(MB_pub, TARGET)
check("published-basis binding lever -> verdict PROVISIONAL", gp["provisional"] is True)
check("provisional verdict warns to measure first-party", "PROVISIONAL" in gp["verdict"])
check("unmeasured_components lists kappa", "kappa_SRME" in gp["unmeasured_components"])

MB_meas = [dict(c, basis="measured") for c in MB_pub]
gm = feasibility_gate(MB_meas, TARGET)
check("all-measured binding lever -> NOT provisional", gm["provisional"] is False)
check("measured verdict has no provisional warning", "PROVISIONAL" not in gm["verdict"])

print(f"\n[PASS] test_feasibility — {n} checks")
