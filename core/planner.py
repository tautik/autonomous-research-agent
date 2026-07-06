"""Layer 3 — PLANNER. A DIY loop (NOT a framework), task-agnostic.

Each round: ORIENT (validate the evaluator by reproducing a known baseline) -> DECIDE (which stage to
attack) -> LAUNCH a worker -> COLLECT (survivors continue past crashes) -> SYNTHESIZE (bank only if it
holds) -> REFLECT (measure INNER-VAL; guards; stop checks at OUR layer, Layer 4). SEALED is opened
ONCE, at the very end, on the champion.

The planner takes a `task` object (the only task-specific part). Required task interface:
  reproduce_baseline() -> {name, value, known, validated}
  surfaces() -> [Surface];  seed_program() -> path
  score(program, split, detailed=False) -> grouped float (or (grouped, per_cat, per_assay))
  cat_lifts(cand, champ) -> {category: tune_lift};  inner_noise() -> float
  open_sealed(program) -> grouped float   # the one-shot final
"""
import json
import os

import openai

from core.experience import Experience
from core.guards import overfit_flag, reproducible
from core.knowledge import Knowledge
from core.ledger import Ledger
from core.recorder import Recorder
from core.spend import SpendTracker
from core.stop import StopController, Verifier
from core.worker import run_worker

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


class Planner:
    def __init__(self, task, run_dir, *, planner_model="openai/gpt-5-mini",
                 verifier_model="anthropic/claude-sonnet-4.6", max_rounds=6, max_wall_clock_s=3600,
                 budget_cap=3.0, worker_iters=20, worker_max_iters=100, plateau_rounds=3,
                 target=None, decide_fn=None, explore_first=False, explore_budget=2.0,
                 explore_steps=10, surface_author=None, num_islands=2, experience_path=None,
                 parallel_evaluations=2):
        self.task = task
        self.run_dir = run_dir
        self.surface_author = surface_author          # inject to override the LLM lever-author (tests)
        self._authored = []                            # surfaces the agent invented mid-run
        self.num_islands = int(num_islands)            # worker search width (config knob)
        self.parallel_evaluations = int(parallel_evaluations)   # concurrent candidate evals (throughput)
        os.makedirs(run_dir, exist_ok=True)
        self.rec = Recorder(run_dir)
        self.ledger = Ledger(os.path.join(run_dir, "ledger.jsonl"))
        # cross-run memory: this run reads what prior runs measured/discovered, and appends its own.
        self.run_id = os.path.basename(os.path.normpath(run_dir))
        self.experience = (Experience(experience_path, task=getattr(task, "name", None))
                           if experience_path else Experience(task=getattr(task, "name", None)))
        self.planner_model = planner_model
        self.worker_iters = worker_iters
        self.worker_max_iters = worker_max_iters
        self.spend = SpendTracker()
        self.decide_fn = decide_fn
        self.explore_first = explore_first
        self.explore_budget = explore_budget
        self.explore_steps = explore_steps
        self.noise = task.inner_noise()
        self.stop = StopController(max_rounds=max_rounds, max_wall_clock_s=max_wall_clock_s,
                                   budget_cap=budget_cap, noise_margin=self.noise,
                                   plateau_rounds=plateau_rounds, target=target)
        self.verifier = Verifier(model=verifier_model, planner_model=planner_model)

    # ---- ORIENT ----
    def orient(self):
        b = self.task.reproduce_baseline()
        self.rec.record("orient", **b)
        self.ledger.add(f"reproduce baseline {b['name']}", "MEASURED", value=b["value"], known=b.get("known"))
        return bool(b.get("validated"))

    # ---- DISCOVER WHAT'S LEFT ----
    def discover(self, champion, surfaces):
        """Navigate autonomously to the binding constraint. If the task exposes a composite objective
        decomposition via residual(), inspect it: find the component still short of target with the
        largest remaining gap. If a SURFACE already moves it, steer DECIDE there. If NO lever exists
        yet, AUTHOR one (author_surface) — the agent invents its own optimization surface for a gap no
        human pre-wired. This is what stops the loop from halting at a maxed sub-score while the
        COMPOSITE is bounded elsewhere, WITHOUT a human pre-picking the lever.
        Task-agnostic: tasks without residual() return None and fall through to the default decide()."""
        if not hasattr(self.task, "residual"):
            return None
        try:
            gaps = self.task.residual(champion)
        except Exception as e:
            self.rec.record("discover", error=str(e)[:400])
            return None
        names = {s.stage for s in surfaces}
        open_gaps = [g for g in gaps if g.get("gap", 0) > 0]
        binding = max(open_gaps, key=lambda g: g["gap"]) if open_gaps else None
        self.rec.record("discover", gaps=gaps, binding=binding["name"] if binding else None)
        if not binding:
            return None
        self.ledger.add(f"discover binding gap -> {binding['name']}", "PREDICTED",
                        gaps=[{g["name"]: g.get("gap")} for g in gaps])
        self.experience.discovery(self.run_id, f"binding composite gap = {binding['name']}",
                                  gap=binding.get("gap"), gaps={g["name"]: g.get("gap") for g in gaps})
        if binding.get("surface") in names:                    # a lever already exists — go there
            return binding["surface"]
        return self.author_surface(binding)                    # no lever yet — invent one

    # ---- SELF-AUTHOR A LEVER ----
    def author_surface(self, gap):
        """Invent a new optimization surface for a discovered gap that has no lever yet. Ask the brain
        to WRITE a seed program (with EVOLVE-BLOCK markers) + an evaluator (evaluate(path)->{combined_
        score}) targeting exactly this component, from the task description + the Surface contract.
        Static-gate it (both compile, evaluator defines evaluate, seed has EVOLVE-BLOCK); the FIRST
        worker round then validates it at runtime (a broken evaluator just yields an empty worker, which
        the loop already survives). General: any task whose objective decomposes into components can get
        a self-built lever for an unaddressed one — no human writes the surface."""
        # PREFER the general correct-by-construction ensemble surface if the task exposes this component's
        # predictions + scorer (the agent instantiates a proven lever, not LLM-guessed code). Fall back to
        # free-form LLM authoring only when no such primitive exists.
        spec = getattr(self.task, "component_spec", lambda n: None)(gap.get("name"))
        if spec is not None and self.surface_author is None:
            from core.ensemble_surface import make_ensemble_surface
            try:
                surface = make_ensemble_surface(spec, os.path.join(self.run_dir, "authored"))
                self._authored.append(surface)
                self.rec.record("author", gap=gap.get("name"), status="ensemble_surface", stage=surface.stage)
                self.ledger.add(f"instantiate ensemble surface '{surface.stage}' for {gap.get('name')}", "PREDICTED")
                self.experience.discovery(self.run_id,
                                          f"instantiated ensemble surface for component '{gap.get('name')}'")
                return surface.stage
            except Exception as e:
                self.rec.record("author", gap=gap.get("name"), status="ensemble_error", error=str(e)[:300])
                # fall through to LLM authoring
        author = self.surface_author or self._llm_author
        try:
            surface = author(gap, self.task, os.path.join(self.run_dir, "authored"))
        except Exception as e:
            self.rec.record("author", gap=gap.get("name"), status="error", error=str(e)[:400])
            self.ledger.add(f"author surface for {gap.get('name')}", "NOT-DONE", error=str(e)[:200])
            return None
        if surface is None:
            self.rec.record("author", gap=gap.get("name"), status="rejected")
            self.ledger.add(f"author surface for {gap.get('name')}", "NOT-DONE", reason="failed static gate")
            self.experience.failure(self.run_id, f"author lever for {gap.get('name')}",
                                    why="failed static gate")
            return None
        self._authored.append(surface)
        self.rec.record("author", gap=gap.get("name"), status="authored", stage=surface.stage)
        self.ledger.add(f"authored lever '{surface.stage}' for {gap.get('name')}", "PREDICTED")
        self.experience.discovery(self.run_id, f"self-authored lever '{surface.stage}' for {gap.get('name')}")
        return surface.stage

    def _llm_author(self, gap, task, out_root):
        """Default author: prompt the brain for a seed program + evaluator, write them, static-gate."""
        import py_compile
        from core.pipeline import Surface
        if not os.environ.get("OPENROUTER_API_KEY"):
            return None
        task_md = task.task_md() if hasattr(task, "task_md") else ""
        stage = f"auto_{gap['name']}"
        d = os.path.join(out_root, stage)
        os.makedirs(d, exist_ok=True)
        prompt = (
            "You are extending an autonomous optimizer. Invent a NEW optimization surface to move ONE "
            f"objective component the current levers don't touch.\n\nCOMPONENT TO MOVE: {json.dumps(gap)}\n\n"
            f"TASK CONTEXT:\n{task_md[:3000]}\n\n"
            "Write TWO Python files:\n"
            "1) initial_program.py — a seed with a function wrapped in '# EVOLVE-BLOCK-START' / "
            "'# EVOLVE-BLOCK-END' markers; inference-only, deterministic, no training.\n"
            "2) evaluator.py — defines evaluate(program_path) -> {'combined_score': float} where HIGHER "
            "is better for this component (negate if the metric is lower-is-better). It must load the "
            "same data the task uses, run the seed's function, and return a finite float; wrap in "
            "try/except returning {'combined_score': 0.0} on any failure.\n\n"
            'Reply ONLY JSON: {"initial_program": "<source>", "evaluator": "<source>"}.')
        try:
            c = openai.OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url=OPENROUTER_BASE)
            r = c.chat.completions.create(model=self.planner_model, temperature=0.3,
                                          messages=[{"role": "user", "content": prompt}],
                                          extra_body={"usage": {"include": True}})
            self.spend.add_response(r)
            txt = r.choices[0].message.content
            obj = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
        except Exception:
            return None
        sp, ev = os.path.join(d, "initial_program.py"), os.path.join(d, "evaluator.py")
        open(sp, "w").write(obj.get("initial_program", ""))
        open(ev, "w").write(obj.get("evaluator", ""))
        # static gate: both compile, evaluator defines evaluate, seed has an EVOLVE-BLOCK
        try:
            py_compile.compile(sp, doraise=True)
            py_compile.compile(ev, doraise=True)
        except Exception:
            return None
        if "def evaluate" not in open(ev).read() or "EVOLVE-BLOCK-START" not in open(sp).read():
            return None
        return Surface(stage, stage, sp, ev)

    # ---- DECIDE ----
    def decide(self, surfaces, history, prefer=None):
        if prefer:                                             # navigate to the discovered binding gap
            for s in surfaces:
                if s.stage == prefer:
                    return s
        if self.decide_fn:
            return self.decide_fn(surfaces, history)
        if len(surfaces) == 1 or not os.environ.get("OPENROUTER_API_KEY"):
            return surfaces[0]
        names = [s.stage for s in surfaces]
        prompt = ("You are orchestrating an optimization. Pick the next pipeline STAGE to attack to "
                  "raise inner-validation score. Stages: " + str(names) + ". Recent inner-val history: "
                  + str(history) + '. Reply ONLY JSON: {"stage": "<one of the stages>"}.')
        try:
            c = openai.OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url=OPENROUTER_BASE)
            r = c.chat.completions.create(model=self.planner_model, temperature=0.2,
                                          messages=[{"role": "user", "content": prompt}],
                                          extra_body={"usage": {"include": True}})
            self.spend.add_response(r)
            txt = r.choices[0].message.content
            stage = json.loads(txt[txt.find("{"): txt.rfind("}") + 1]).get("stage")
            for s in surfaces:
                if s.stage == stage:
                    return s
        except Exception:
            pass
        return surfaces[0]

    # ---- the loop ----
    def run(self):
        prior = self.experience.summary()      # RESUME: episodic (what runs 1..N-1 measured/discovered)
        knowledge = Knowledge(getattr(self.task, "name", "")).render()   # + semantic (distilled current truth)
        self.rec.record("resume", prior_runs=prior["prior_runs"], measured=prior["measured"],
                        failures=prior["failures"], knowledge=knowledge)
        if prior["prior_runs"]:
            self.ledger.add(f"resume from {prior['prior_runs']} prior run(s): {prior['measured']}",
                            "PREDICTED")
        if not self.orient():
            self.rec.record("stop", reason="evaluator unvalidatable")
            return {"status": "stopped", "reason": "evaluator unvalidatable"}

        # optional EXPLORE phase: let the agent research + test signal ideas itself before searching
        if self.explore_first and hasattr(self.task, "explore"):
            cov = self.task.explore(os.path.join(self.run_dir, "explore"),
                                    budget=self.explore_budget, max_steps=self.explore_steps)
            self.rec.record("explore", coverage=cov.get("coverage"), cost=cov.get("cost"))

        champion = self.task.seed_program()
        champ_tune = self.task.score(champion, "tune")
        champ_inner = self.task.score(champion, "inner_val")
        self.rec.record("score", basis="inner_val", score=champ_inner, round=0, banked=True, tune=champ_tune)
        inner_hist = [champ_inner]
        reason = "completed"
        round_n = 0

        def _stop_reason(hist):
            # plateau/target check, runnable from ANY round (normal, worker-crash, or self-authored) so a
            # stalled loop actually terminates on a plateau instead of running to the hard cap.
            if hist and self.stop.target_beaten(hist[-1]):
                return "target beaten"
            if self.stop.plateaued(hist):
                v = self.verifier.confirm_stop(hist, self.noise, "best inner-val plateaued",
                                               target=self.stop.target)
                self.rec.record("verifier", **v)
                if v.get("stop"):
                    return "verified plateau"
            return None

        while True:
            hs = self.stop.hard_stop(round_n, self.spend.total)
            if hs:
                reason = hs
                break
            round_n += 1
            surfaces = self.task.surfaces() + self._authored   # pre-built + agent-invented levers
            binding = self.discover(champion, surfaces)        # discover what's left; may author a lever
            surfaces = self.task.surfaces() + self._authored   # include any surface just authored
            surface = self.decide(surfaces, inner_hist, prefer=binding)
            self.rec.record("round", n=round_n, stage=surface.stage, binding=binding)

            wd = os.path.join(self.run_dir, f"round_{round_n}_{surface.stage}")
            start = champion if surface.stage == "squeeze" else surface.initial_program
            r = run_worker(start, surface.evaluator, workdir=wd, iterations=self.worker_iters,
                           max_iters=self.worker_max_iters, num_islands=self.num_islands,
                           parallel_evaluations=self.parallel_evaluations, eval_timeout=300,
                           wall_clock_timeout=1800)
            if r["status"] != "ok" or not r.get("best_program"):
                self.rec.record("worker", status=r["status"], stage=surface.stage, error=r.get("error"))
                inner_hist.append(champ_inner)            # survivors continue past a crash
                sr = _stop_reason(inner_hist)
                if sr:
                    reason = sr
                    break
                continue

            cand, cand_tune = r["best_program"], r["best_score"]
            # SELF-AUTHORED surfaces optimize a DIFFERENT objective/contract than the primary one, so we
            # do NOT force them through task.score() (which assumes the primary program contract) or bank
            # them as the primary champion. We record the authored surface's OWN metric (the worker's
            # combined_score) to cross-run memory as an exploratory result, keep the primary champion
            # unchanged, and move on. This lets the agent run authored levers end-to-end without a crash.
            if surface.stage in {s.stage for s in self._authored}:
                self.rec.record("authored_result", stage=surface.stage, score=round(cand_tune, 6))
                self.ledger.add(f"explore authored '{surface.stage}' r{round_n}", "MEASURED",
                                value=round(cand_tune, 6))
                self.experience.measured(self.run_id, f"authored_{surface.stage}", round(cand_tune, 6),
                                         surface=surface.stage, note="exploratory (own metric, not F1)")
                inner_hist.append(champ_inner)            # primary champion unchanged
                sr = _stop_reason(inner_hist)
                if sr:
                    reason = sr
                    break
                continue

            cand_inner = self.task.score(cand, "inner_val")
            # SELF-TEST: reproducible + sane before anything is banked
            ok_repro, _ = reproducible(lambda: self.task.score(cand, "inner_val"), tol=1e-6)
            tune_lift, inner_lift = cand_tune - champ_tune, cand_inner - champ_inner
            cat_lifts = self.task.cat_lifts(cand, champion)
            flagged, why = overfit_flag(tune_lift, inner_lift, cat_lifts, self.noise)
            # Bank a TUNE improvement UNLESS it looks like overfit (concentrated in one category, or
            # inner-val drops beyond noise). Inner-val is too noisy to *confirm* small gains, so we use
            # it as an overfit guard, not a gate — the honest "improve tune, guard with inner-val" rule.
            banked = ok_repro and (tune_lift > 0) and not flagged
            if banked:
                champion, champ_tune, champ_inner = cand, cand_tune, cand_inner
            inner_hist.append(champ_inner)
            self.rec.record("score", basis="inner_val", score=champ_inner, round=round_n,
                            cand_inner=round(cand_inner, 4), cand_tune=round(cand_tune, 4),
                            banked=banked, reproducible=ok_repro, overfit_reasons=why)
            self.ledger.add(f"evolve {surface.stage} r{round_n}", "MEASURED",
                            value=round(cand_inner, 4), tune=round(cand_tune, 4), banked=banked)

            sr = _stop_reason(inner_hist)
            if sr:
                reason = sr
                break

        sealed = self.task.open_sealed(champion)        # ONE-shot, only here
        self.rec.record("final", champion=champion, inner_val=round(champ_inner, 4),
                        tune=round(champ_tune, 4), sealed=round(sealed, 4), rounds=round_n, reason=reason)
        self.ledger.add("final champion sealed grade", "MEASURED", value=round(sealed, 4))
        # append THIS run's outcome so the NEXT run resumes from it (no hardcoding)
        self.experience.measured(self.run_id, "sealed_score", round(sealed, 4), basis="sealed")
        self.experience.append(self.run_id, "run", status="done", reason=reason, rounds=round_n,
                               sealed=round(sealed, 4), inner_val=round(champ_inner, 4))
        return {"status": "done", "reason": reason, "rounds": round_n, "champion": champion,
                "inner_val": champ_inner, "tune": champ_tune, "sealed": sealed,
                "planner_spend": self.spend.total}
