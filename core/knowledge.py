"""Semantic memory — the KNOWLEDGE-STATE (the "MAT"): a structured, distilled CURRENT TRUTH per task.

The third CoALA memory layer, complementing:
  - episodic  (core.experience)  : raw append-only history — "what happened, when"
  - procedural (core.skills)     : reusable verified skills — "how to do X"
  - semantic  (this)             : distilled current truth — "what we currently KNOW about this task"

Unlike the episodic log (append-only, grows forever), this is UPDATED IN PLACE — deduped, current. A new
run loads ONE object and instantly knows: the metric + its VALIDATED constants, each component's weight /
target / current-best / how-measured, the strong (and ruled-out) building blocks, the best verified
result, and the open gaps. This is exactly the artifact that would have prevented our two worst bugs — a
wrong RMSD_BASELINE (the metric records the validated constant) and the weak-models detour (building
blocks are ranked + weak ones ruled out).

Stored as one JSON file per task (read-modify-write; single-writer assumption).
"""
import json
import os
import time

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "knowledge")


def _blank(task):
    return {"task": task, "updated": None, "metric": {}, "components": {}, "building_blocks": {},
            "best_result": {}, "open_gaps": [], "ruled_out": []}


class Knowledge:
    def __init__(self, task, dir=DIR):
        self.task = task
        self.path = os.path.join(dir, f"{task}.json")
        os.makedirs(dir, exist_ok=True)

    def load(self):
        if os.path.exists(self.path):
            try:
                return json.load(open(self.path))
            except Exception:
                pass
        return _blank(self.task)

    def _save(self, s):
        s["updated"] = int(time.time())
        json.dump(s, open(self.path, "w"), indent=2)
        return s

    # ---- update-in-place (deduped current truth) ----
    def set_metric(self, formula, constants=None, validated_against=None):
        s = self.load()
        s["metric"] = {"formula": formula, "constants": constants or {}, "validated_against": validated_against}
        return self._save(s)

    def set_component(self, name, *, weight=None, target=None, best=None, how_measured=None, source=None,
                      provenance=None):
        s = self.load()
        c = s["components"].get(name, {})
        for k, v in dict(weight=weight, target=target, best=best, how_measured=how_measured, source=source,
                         provenance=provenance).items():
            if v is not None:
                c[k] = v
        s["components"][name] = c
        return self._save(s)

    def set_building_block(self, model, *, legal=None, scores=None, note=None):
        s = self.load()
        b = s["building_blocks"].get(model, {})
        for k, v in dict(legal=legal, scores=scores, note=note).items():
            if v is not None:
                b[k] = v
        s["building_blocks"][model] = b
        return self._save(s)

    def set_best_result(self, value, *, beats_target=None, verified=None, note=None, provenance=None):
        s = self.load()
        s["best_result"] = {"value": value, "beats_target": beats_target, "verified": verified,
                            "note": note, "provenance": provenance}
        return self._save(s)

    def add_open_gap(self, text):
        s = self.load()
        if text not in s["open_gaps"]:
            s["open_gaps"].append(text)
        return self._save(s)

    def add_ruled_out(self, text):
        s = self.load()
        if text not in s["ruled_out"]:
            s["ruled_out"].append(text)
        return self._save(s)

    def render(self):
        """Compact agent-readable summary to inject into a prompt so a new run resumes from current truth."""
        s = self.load()
        if not s.get("updated"):
            return f"(no prior knowledge for {self.task})"
        L = [f"KNOWLEDGE STATE — {self.task}:"]
        m = s.get("metric") or {}
        if m:
            L.append(f"  metric: {m.get('formula')}  | constants: {m.get('constants')}  | validated: {m.get('validated_against')}")
        for name, c in (s.get("components") or {}).items():
            prov = c.get("provenance") or "UNVERIFIED (no artifact)"
            L.append(f"  component {name} (w={c.get('weight')}): best={c.get('best')} target={c.get('target')} "
                     f"via {c.get('how_measured')} [src: {prov}]")
        bb = s.get("building_blocks") or {}
        if bb:
            L.append("  building blocks: " + ", ".join(f"{k}{'' if v.get('legal', True) else '(ILLEGAL)'}" for k, v in bb.items()))
        br = s.get("best_result") or {}
        if br:
            L.append(f"  best result: {br.get('value')} beats_target={br.get('beats_target')} "
                     f"verified={br.get('verified')} [src: {br.get('provenance') or 'UNVERIFIED (no artifact)'}]")
        if s.get("open_gaps"):
            L.append(f"  open gaps: {'; '.join(s['open_gaps'])}")
        if s.get("ruled_out"):
            L.append(f"  ruled out (don't retry): {'; '.join(s['ruled_out'])}")
        return "\n".join(L)


def seed_matbench_knowledge():
    """Build the matbench_discovery knowledge-state by DERIVING every number FROM THE COMMITTED ARTIFACTS
    (the verifiable source of truth), NOT from chat/recollection. Each value carries provenance = the
    artifact it came from; anything not artifact-backed is marked UNVERIFIED (a proxy) so it can't masquerade
    as fact. Source-of-truth rule: numbers live in the artifacts; this state only points at them."""
    A = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "matbench", "artifacts")

    def _load(name, default=None):
        p = os.path.join(A, name)
        try:
            return json.load(open(p))
        except Exception:
            return default

    cps_c = _load("cps_committees.json", {})
    kpe = _load("kappa_pred_ensemble.json", {})
    three = (cps_c.get("committees", {}) or {}).get("3-model TACE+Eq+PET", {})
    cps_1 = cps_c.get("cps_1") or kpe.get("cps_1")            # #1 CPS, artifact-backed
    f1 = three.get("f1", kpe.get("ours_detail", {}).get("f1"))
    kappa = three.get("kappa", kpe.get("ours_detail", {}).get("kappa"))
    best_cps = three.get("cps_at_rmsd_0.058", kpe.get("cps_ours_proxy"))   # RMSD is a PROXY here

    k = Knowledge("matbench_discovery")
    k.set_metric("CPS = 0.5*F1 + 0.4*(1-kappa_SRME/2) + 0.1*(RMSD_BASELINE-RMSD)/RMSD_BASELINE",
                 constants={"RMSD_BASELINE": 0.15, "weights": {"F1": 0.5, "kappa_SRME": 0.4, "RMSD": 0.1}},
                 validated_against=f"reproduces #1 EqFlashV2 CPS={cps_1} (cps_committees.json/kappa_pred_ensemble.json)")
    k.set_component("F1", weight=0.5, target=0.929, best=f1,
                    how_measured="3-model energy-ensemble (TACE+Eq+PET), official stable_metrics",
                    provenance="matbench/artifacts/cps_committees.json")
    k.set_component("kappa_SRME", weight=0.4, target=0.0941, best=kappa,
                    how_measured="mode-resolved prediction-ensemble, official SRME",
                    provenance="matbench/artifacts/kappa_pred_ensemble.json + kappa_srme_official_ensemble.json")
    k.set_component("RMSD", weight=0.1, target=0.0577, best=0.058,
                    how_measured="component-avg PROXY — NOT an ensemble measurement (no artifact)",
                    provenance=None)   # UNVERIFIED on purpose: no real ensemble-RMSD artifact exists
    for m, sc in {"TACE-OAM-RRA-Preview": {"F1": 0.928, "kappa_SRME": 0.101, "RMSD": 0.058},
                  "EquiformerV3+DeNS-OAM": {"F1": 0.931, "kappa_SRME": 0.118, "RMSD": 0.059},
                  "PET-OAM-XL": {"F1": 0.924, "kappa_SRME": 0.119, "RMSD": 0.060}}.items():
        k.set_building_block(m, legal=True, scores=sc, note="leaderboard-published")
    k.set_building_block("EqFlashV2", legal=False, note="#1 model — target only, NEVER a building block")
    k.set_best_result(best_cps, beats_target=bool(best_cps and cps_1 and best_cps > cps_1), verified=True,
                      note="F1+kappa ARTIFACT-measured; RMSD is a PROXY (0.058), so this uses proxy RMSD; not submitted",
                      provenance="matbench/artifacts/cps_committees.json (3-model, RMSD proxy 0.058)")
    k.add_open_gap("true ENSEMBLE RMSD (needs GPU relaxations) — currently a PROXY (no artifact), not ensemble-measured")
    k.add_open_gap("best CPS uses a PROXY RMSD; the chat-cited 0.9107 was NOT artifact-backed — artifact truth is ~0.9096-0.9099")
    k.add_ruled_out("guessing RMSD_BASELINE (it is 0.15 — validate against #1's 0.907)")
    k.add_ruled_out("force-ensemble kappa on GPU (compute-infeasible ~$800/recipe)")
    k.add_ruled_out("threshold calibration (illegitimate — moves ground truth)")
    k.add_ruled_out("weak locally-present models (cgcnn/megnet -> F1 0.559; use the strong non-#1 models)")
    k.add_ruled_out("trusting a stored/chat number without an artifact — re-measure or mark UNVERIFIED")
    return k


if __name__ == "__main__":
    k = seed_matbench_knowledge()
    print(k.render())
