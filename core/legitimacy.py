"""PROVENANCE TAGS + LEGITIMACY LINTER — a static, model-free gate that catches the two ways we produced
fake/gray "wins": (1) building a headline from other teams' PUBLISHED outputs, and (2) mixing provenances
or letting a tuned knob touch the ground truth.

Every metric that feeds a headline carries a provenance tag:
  - first_party : we RAN the model/scorer ourselves on the eval data (the only legit basis for a claim)
  - published   : reused from someone else's released prediction/metric files (NOT a submittable result)
  - proxy       : an estimate/approximation, not the official scorer on real data

Rules enforced (all the fake-win patterns we actually hit):
  R1  A headline claiming `first_party` must have EVERY contributing metric first_party. Any `published`
      contributor => illegitimate (the retracted CPS 0.9088 averaged published preds).
  R2  A composite headline (e.g. CPS from F1+kappa+RMSD) must have all components from the SAME provenance
      AND, ideally, the SAME system/calculator — you cannot pair an ensemble's F1 with one model's kappa
      and call it one entry ("constructed combination").
  R3  No tuned parameter may also be an input to the GROUND TRUTH (a knob that moves the labels is leakage,
      e.g. tuning the stability threshold that also defines classify_stable).
This is deterministic and cheap — it runs before the LLM referee and before any GPU spend.
"""

PROVENANCE = ("first_party", "published", "proxy")


def lint_claim(components, *, claim_provenance="first_party", same_system_required=True):
    """components: list of dicts {name, provenance[, system]}. Returns {legit: bool, objections: [str]}.
    A legit first-party claim needs every component first_party (R1), same provenance (R2), and — if
    same_system_required — the same `system` label across components (R2, the constructed-combination trap).
    """
    objections = []
    provs = set()
    for c in components:
        p = c.get("provenance")
        if p not in PROVENANCE:
            objections.append(f"component '{c.get('name','?')}' has invalid/absent provenance {p!r} "
                              f"(must be one of {PROVENANCE})")
        else:
            provs.add(p)
    # R1: no published contributor in a first-party claim
    if claim_provenance == "first_party":
        pub = [c["name"] for c in components if c.get("provenance") == "published"]
        if pub:
            objections.append(f"R1 VIOLATION: headline claims first-party but reuses PUBLISHED outputs "
                              f"for {pub} — reusing others' released files is not a submittable result.")
        prox = [c["name"] for c in components if c.get("provenance") == "proxy"]
        if prox:
            objections.append(f"R1: components {prox} are PROXY (estimates), not measured — cannot certify "
                              f"a first-party headline on estimates.")
    # R2: uniform provenance
    if len(provs) > 1:
        objections.append(f"R2 VIOLATION: headline mixes provenances {sorted(provs)} — a single entry must "
                          f"be one consistent provenance.")
    # R2: same system/calculator (the constructed-combination trap: ensemble-F1 + single-model-kappa)
    if same_system_required:
        systems = {c.get("system") for c in components if c.get("system") is not None}
        if len(systems) > 1:
            objections.append(f"R2 VIOLATION: components come from DIFFERENT systems {sorted(systems)} — a "
                              f"coherent entry must produce all metrics from the SAME system/calculator "
                              f"(cannot pair an ensemble's F1 with a different model's kappa).")
    return {"legit": not objections, "objections": objections}


def check_no_ground_truth_mutation(tuned_params, ground_truth_inputs):
    """R3: a tuned knob that also feeds the ground truth is leakage (e.g. tuning the stability threshold
    that classify_stable uses to define the labels). tuned_params / ground_truth_inputs are name iterables.
    Returns {legit: bool, objections: [str]}."""
    tuned = set(tuned_params or [])
    gt = set(ground_truth_inputs or [])
    overlap = sorted(tuned & gt)
    obj = ([f"R3 VIOLATION: tuned parameter(s) {overlap} also define the GROUND TRUTH — moving a knob that "
            f"moves the labels is leakage, not a real improvement."] if overlap else [])
    return {"legit": not overlap, "objections": obj}


def audit_legitimacy(components, *, claim_provenance="first_party", same_system_required=True,
                     tuned_params=(), ground_truth_inputs=()):
    """Full deterministic legitimacy audit (R1+R2+R3). Returns {legit, objections}."""
    a = lint_claim(components, claim_provenance=claim_provenance, same_system_required=same_system_required)
    b = check_no_ground_truth_mutation(tuned_params, ground_truth_inputs)
    objs = a["objections"] + b["objections"]
    return {"legit": not objs, "objections": objs}
