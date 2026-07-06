"""Procedural memory — a Voyager-style SKILL LIBRARY (the highest-leverage memory layer).

The recurring failure across runs is agents RE-DERIVING (and re-breaking) the same steps from scratch:
onboard package data, validate the scorer against a known value, ensemble a component, pick strong
inputs. Voyager's result: a library of reusable, VERIFIED skills — retrieved by description and composed
on new tasks — was the single biggest driver of cross-task performance (15.3x, and the only method that
transferred zero-shot). So we store our proven levers as skills a future agent recalls instead of
reinventing.

A Skill is a small, reusable, task-AGNOSTIC capability: a natural-language description (for retrieval) +
a code snippet/pattern (for reuse) + when-to-use + a verified flag with evidence. Persisted across runs
in a project-level JSONL (like the episodic experience log, but this is the procedural layer).

Complements the other two CoALA memory layers: episodic = core.experience (raw history), semantic =
the knowledge-state/MAT (distilled current truth), procedural = this (reusable verified skills).
"""
import json
import os
import re
import time

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "skills.jsonl")
_WORD = re.compile(r"[a-z0-9_]+")


def _tokens(text):
    return set(_WORD.findall((text or "").lower()))


class SkillLibrary:
    def __init__(self, path=DEFAULT_PATH):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def add(self, name, description, code, *, tags=(), when_to_use="", verified=False, evidence=""):
        """Register or UPDATE a skill by name (dedup: last write wins). Returns the record."""
        rec = {"ts": time.time(), "name": name, "description": description, "code": code,
               "tags": list(tags), "when_to_use": when_to_use, "verified": bool(verified), "evidence": evidence}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        return rec

    def _load(self):
        if not os.path.exists(self.path):
            return {}
        latest = {}                       # name -> record (last write wins)
        for line in open(self.path):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                latest[r["name"]] = r
            except Exception:
                pass
        return latest

    def all(self):
        return list(self._load().values())

    def get(self, name):
        return self._load().get(name)

    def search(self, query, k=5):
        """Retrieve the top-k skills by keyword overlap of the query against name+description+tags+
        when_to_use (deterministic, dependency-free — no embedding infra needed for a small library).
        Verified skills get a small boost so proven capabilities surface first."""
        q = _tokens(query)
        scored = []
        for r in self._load().values():
            text = " ".join([r["name"], r["description"], " ".join(r.get("tags", [])), r.get("when_to_use", "")])
            overlap = len(q & _tokens(text))
            if overlap == 0:
                continue
            score = overlap + (0.5 if r.get("verified") else 0.0)
            scored.append((score, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:k]]

    def render(self, query=None, k=8):
        """A compact, agent-readable catalog (name — when_to_use [verified]) to inject into a prompt so
        the agent RECALLS skills before building from scratch."""
        skills = self.search(query, k) if query else self.all()[:k]
        if not skills:
            return "(no skills recalled)"
        return "\n".join(f"- {s['name']} — {s.get('when_to_use') or s['description'][:80]}"
                         f"{' [verified]' if s.get('verified') else ''}" for s in skills)


# ---------------- seed the library with our PROVEN, task-agnostic levers ----------------
def seed_default_skills(lib=None):
    lib = lib or SkillLibrary()
    lib.add(
        "validate_scorer_against_known",
        "Validate a scoring formula + its constants by reproducing a KNOWN published value of the exact "
        "(incl. composite) metric from its published inputs. Must match to the published decimals — 'close' "
        "(e.g. 0.460 vs 0.465) means the scorer is WRONG (wrong row/assay set, aggregation order, tie/NaN "
        "handling, sign, or a constant); fix it before trusting any result. Then GATE any win on the "
        "reproduction error: never claim a margin smaller than |your recomputed baseline − published|.",
        code=(
            "def validate_scorer(score_fn, known_inputs, known_value, tol=1e-3):\n"
            "    got = score_fn(**known_inputs)\n"
            "    err = abs(got - known_value)\n"
            "    assert err < tol, f'scorer WRONG (err={err:.4f}): {got} != {known_value} — fix, do not proceed'\n"
            "    return err  # residual reproduction error — your honest noise floor\n"
            "\n"
            "def certify_win(my_result, competitor, reproduction_error):\n"
            "    margin = my_result - competitor\n"
            "    # a win is real ONLY if it clears your scorer's own error; else it's noise\n"
            "    return margin > 0 and margin > reproduction_error\n"),
        tags=["verification", "scorer", "honesty", "reproduce", "constants", "margin"],
        when_to_use="before reporting any derived/composite score or claiming a win over a competitor",
        verified=True,
        evidence="principle: a scorer that doesn't reproduce a known published value EXACTLY is wrong, and "
                 "a margin smaller than the residual reproduction error is noise, not a win. (Specific run "
                 "outcomes live in episodic memory / experience.jsonl, recorded from real runs — not here.)")
    lib.add(
        "reproduce_baseline_first",
        "Reproduce a PUBLISHED single-model/reference number with the official scorer before trusting the "
        "pipeline. A number you can't reproduce isn't a result.",
        code=(
            "# load reference preds + official scorer, compute, compare to the published value\n"
            "assert abs(official_scorer(ref_preds, truth) - published) < tol\n"),
        tags=["verification", "baseline", "onboard", "scorer"],
        when_to_use="right after onboarding data, to validate the scorer",
        verified=True,
        evidence="principle: a result you can't reproduce from published inputs isn't a result — reproduce "
                 "a known published number first to validate the whole pipeline before trusting your own")
    lib.add(
        "onboard_package_data",
        "Get benchmark data the way it's actually distributed: usually a PACKAGE + loader (pip install X; "
        "X.load_...()), not a raw URL. Run it in a network-capable provisioned box (CUA), persist the "
        "needed slice to the cache volume, then pull it into the local workspace. Never fall back to a "
        "synthetic toy on a failed fetch — find the documented path.",
        code=(
            "# on CUA (network): pip install <pkg>; python -c 'import pkg; pkg.load(...).to_parquet(\"/cache/d.parquet\")'\n"
            "# then locally: pull_cache('d.parquet', 'd.parquet') -> use it\n"),
        tags=["data", "onboard", "cua", "package", "download", "pull_cache"],
        when_to_use="when the benchmark data/preds come via a package or per-model download",
        verified=True,
        evidence="principle: benchmark data usually ships via the package's own loader, not a guessable "
                 "file URL — install the package and call its loader instead of guessing raw URLs")
    lib.add(
        "ensemble_component_predictions",
        "For a composite objective, move a weak component by ENSEMBLING several strong models' published "
        "predictions for it (mean/robust combine) and re-scoring with the official metric. A committee "
        "beats any single model; near-free when predictions are published. See core.ensemble_surface.",
        code=(
            "import numpy as np\n"
            "def combine(preds):  # preds: {model: array}; EVOLVE this (weights/trim/robust)\n"
            "    return np.mean([np.asarray(v, float) for v in preds.values()], axis=0)\n"
            "# score = official_scorer(combine(preds))\n"),
        tags=["ensemble", "lever", "combine", "committee", "component"],
        when_to_use="to improve a weak objective component from multiple models' predictions",
        verified=True,
        evidence="principle: averaging diverse models' published predictions is a near-free, training-free "
                 "lever that often beats the best single model — no GPU, just arithmetic on real preds")
    lib.add(
        "pick_strong_building_blocks",
        "Use the STRONGEST legal building blocks, not the most convenient/locally-present ones. Rank "
        "candidates by published score; if a component you built scores far below the target, you picked "
        "weak inputs — go download the strong ones.",
        code=(
            "cands = sorted(models, key=lambda m: m.published_score, reverse=True)\n"
            "assert my_component_score > target * 0.9, 'weak inputs — get the strong models'\n"),
        tags=["models", "strong", "inputs", "sanity", "building_blocks"],
        when_to_use="when choosing which models/methods to combine",
        verified=True,
        evidence="principle: a frontier result can't be built from weak inputs — pick building blocks near "
                 "the top of the legal range, not whatever happens to be on disk")
    lib.add(
        "diagnose_errors_and_test_signal",
        "When you PLATEAU below target, find the MISSING signal from your OWN errors (not by copying the "
        "leader): (1) attribute per-item error to the weakest slices, (2) hypothesize the latent factor those "
        "failing cases share, (3) generate a candidate signal that supplies it, (4) keep it ONLY if it "
        "improves HELD-OUT (blend weight picked on tune, delta measured on held-out) — never fit weights to "
        "eval labels (leakage). A plateau is a SIGNAL gap, not a search gap.",
        code=(
            "import numpy as np\n"
            "from scipy.stats import rankdata\n"
            "\n"
            "def weak_slices(df, err_col, by):\n"
            "    # where am I worst? rank slices by mean error (highest first = what a NEW signal must fix)\n"
            "    return df.groupby(by)[err_col].agg(['mean', 'count']).sort_values('mean', ascending=False)\n"
            "\n"
            "def marginal_value(score_fn, base, candidate, tune_idx, test_idx, grid=11):\n"
            "    # Does ADDING candidate to base help OUT-OF-SAMPLE? score_fn(pred_full, idx)->metric on subset.\n"
            "    # Pick blend weight w on TUNE (one scalar), then REPORT the delta on HELD-OUT test.\n"
            "    rb, rc = rankdata(base), rankdata(candidate)\n"
            "    best_w, best_tune = 0.0, score_fn(rb, tune_idx)\n"
            "    for w in np.linspace(0, 1, grid):\n"
            "        s = score_fn((1 - w) * rb + w * rc, tune_idx)\n"
            "        if s > best_tune:\n"
            "            best_tune, best_w = s, w\n"
            "    blend = (1 - best_w) * rb + best_w * rc\n"
            "    test_delta = score_fn(blend, test_idx) - score_fn(rb, test_idx)\n"
            "    return {'weight': float(best_w), 'test_delta': float(test_delta)}  # keep signal iff delta>noise\n"),
        tags=["discovery", "error-analysis", "signal", "plateau", "held-out", "marginal"],
        when_to_use="when recombining current inputs has plateaued below target — find + test a NEW signal",
        verified=True,
        evidence="principle: a plateau is a SIGNAL gap not a search gap; discover the missing signal from your "
                 "OWN error pattern (not by copying the leader), and it must EARN its place on held-out")
    lib.add(
        "feasibility_gate_before_spend",
        "BEFORE spending compute to beat a target on a COMPOSITE metric, compute whether the target is even "
        "reachable. Decompose the metric into weighted components; for EACH, estimate reachable_norm (the "
        "best normalized value you can actually achieve under your constraints — a movable lever that's "
        "label-noise-capped stays capped) and whether it's MOVABLE (inference-time work can change it) or "
        "FROZEN (a model-quality property training baked in). If the weighted ceiling < target AND the "
        "binding wall is FROZEN, the win is impossible inference-only: certify the negative, do NOT spend. "
        "This fires at round 0 for ~$0 instead of after a day of GPU.",
        code=(
            "from core.feasibility import feasibility_gate, classify_winnability\n"
            "# components: [{name, weight, reachable_norm in [0,1], movable: bool, floor_reason}]\n"
            "g = feasibility_gate(components, target)          # {feasible, ceiling, binding_frozen, verdict}\n"
            "w = classify_winnability(components, target)      # 'model-quality wall' vs 'inference-method board'\n"
            "if g['binding_frozen']:\n"
            "    finish(f\"INFEASIBLE inference-only: {g['verdict']}\")  # certify the negative, don't spend\n"),
        tags=["feasibility", "ceiling", "binding-lever", "winnability", "cost", "stop", "composite-metric"],
        when_to_use="at ORIENT, before committing any GPU/compute to beat a composite-metric target",
        verified=True,
        evidence="principle: the achievable ceiling = weighted sum of each component's BEST reachable value; "
                 "if that's below target and the binding term is frozen (model-quality), no inference-time "
                 "effort wins — spending to confirm it is waste. Decompose + gate before you spend.")
    lib.add(
        "provenance_legitimacy_lint",
        "Every metric feeding a headline carries a PROVENANCE: first_party (we ran it), published (reused "
        "others' released files — NOT submittable), proxy (estimate). A legit claim needs ALL components "
        "first_party, the SAME provenance, and ideally the SAME system/calculator (you cannot pair an "
        "ensemble's F1 with one model's kappa and call it one entry). And no tuned knob may also define the "
        "ground truth (that's leakage). Run this deterministic lint BEFORE the referee and before spending.",
        code=(
            "from core.legitimacy import audit_legitimacy\n"
            "# components: [{name, provenance: 'first_party'|'published'|'proxy', system}]\n"
            "a = audit_legitimacy(components, claim_provenance='first_party',\n"
            "                     tuned_params=my_tuned, ground_truth_inputs=label_inputs)\n"
            "assert a['legit'], a['objections']  # e.g. reusing published preds, or a threshold that moves labels\n"),
        tags=["legitimacy", "provenance", "honesty", "leakage", "first-party", "linter"],
        when_to_use="before claiming any headline number, especially ensembles/combinations",
        verified=True,
        evidence="principle: a result is only legit if we RAN it (first-party), one consistent provenance and "
                 "system, and no tuned param touches the labels. Reusing published preds / mixing systems / "
                 "tuning a ground-truth knob are the recurring fake-win patterns — lint them out deterministically.")
    return lib


if __name__ == "__main__":
    lib = seed_default_skills()
    print(f"seeded {len(lib.all())} skills -> {lib.path}")
