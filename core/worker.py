"""Layer 1 — WORKER. A thin wrapper over OpenEvolve (vendored, pinned 80945ed).

run_worker(...) -> {best_program, best_score, artifacts, status, ...}

OpenEvolve PROVIDES (we do NOT rebuild): the inner evolve loop, islands + migration, MAP-Elites
archive, prompt sampler, LLM ensemble, artifact side-channel, checkpoints. We only orchestrate:
build a config, launch the subprocess in an isolated workdir, bound it, harvest the best program.

BUDGET (§8): the PRIMARY guard is the deterministic `iterations` cap (bounds spend before it
happens), plus an optional wall-clock timeout. We do NOT poll OpenRouter's credits meter here — it
lags and reads 0 on this BYOK account. Spend is bounded by the caps, which are caller-supplied
(runtime args), never hardcoded.

RESILIENCE: a crashed/timed-out worker is caught and returned with status set; it never raises, so
survivors can continue. Workers are RESUMABLE via `resume_from` (an OpenEvolve checkpoint dir).
"""
import json
import os
import signal
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNPY = os.path.join(ROOT, "vendor", "openevolve", "openevolve-run.py")
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MUTATOR = "google/gemini-3.1-flash"  # Gemini 3.1 Flash (stronger than flash-lite); config knob, env MUTATOR_MODEL overrides


def build_config(*, iterations, checkpoint_interval, mutator_model, num_islands,
                 parallel_evaluations, eval_timeout, max_code_length, random_seed,
                 system_message, overrides=None):
    """Canonical OpenEvolve config (new llm.models[] schema, verified at pin 80945ed)."""
    cfg = {
        "max_iterations": int(iterations),
        "checkpoint_interval": int(checkpoint_interval),
        "random_seed": int(random_seed),
        "diff_based_evolution": True,
        "max_code_length": int(max_code_length),
        "llm": {
            "api_base": OPENROUTER_BASE,
            "models": [{"name": mutator_model, "weight": 1.0}],
            "temperature": 0.8,
            "max_tokens": 8000,
        },
        "prompt": {"system_message": system_message},
        "database": {"num_islands": int(num_islands)},
        "evaluator": {"timeout": int(eval_timeout), "parallel_evaluations": int(parallel_evaluations)},
    }
    if overrides:
        _deep_update(cfg, overrides)
    return cfg


def _deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            _deep_update(d[k], v)
        else:
            d[k] = v
    return d


def latest_checkpoint(out_dir):
    """Return the highest-numbered checkpoint dir under out_dir, or None."""
    cps = os.path.join(out_dir, "checkpoints")
    if not os.path.isdir(cps):
        return None
    nums = []
    for name in os.listdir(cps):
        if name.startswith("checkpoint_") and name[len("checkpoint_"):].isdigit():
            nums.append(int(name[len("checkpoint_"):]))
    if not nums:
        return None
    return os.path.join(cps, f"checkpoint_{max(nums)}")


def run_worker(initial_program, evaluator, *, workdir, iterations, max_iters=100,
               checkpoint_interval=5, mutator_model=None, num_islands=3,
               parallel_evaluations=2, eval_timeout=120, max_code_length=12000,
               random_seed=42, resume_from=None, wall_clock_timeout=None,
               system_message=("Improve the program to maximize the evaluator's combined_score. "
                                "Keep the same function signature; vectorized, deterministic, finite.")):
    """Launch one OpenEvolve run and return the best program + score. Never raises.

    `iterations` is hard-clamped to [1, max_iters] — the §8 PRIMARY budget guard. This bounds worker
    spend BEFORE it happens and is NON-overridable upward by a caller/planner (a planner may request
    fewer but never more than the runtime-set ceiling). max_iters is a runtime arg, not a $ figure.
    """
    iterations = max(1, min(int(iterations), int(max_iters)))
    workdir = os.path.abspath(workdir)   # absolute so --output isn't re-resolved against subprocess cwd
    os.makedirs(workdir, exist_ok=True)
    out_dir = os.path.join(workdir, "openevolve_output")
    cfg_path = os.path.join(workdir, "config.yaml")
    log_path = os.path.join(workdir, "worker.log")
    mutator_model = mutator_model or os.environ.get("MUTATOR_MODEL") or DEFAULT_MUTATOR

    cfg = build_config(iterations=iterations, checkpoint_interval=checkpoint_interval,
                       mutator_model=mutator_model, num_islands=num_islands,
                       parallel_evaluations=parallel_evaluations, eval_timeout=eval_timeout,
                       max_code_length=max_code_length, random_seed=random_seed,
                       system_message=system_message)
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    if not os.environ.get("OPENROUTER_API_KEY"):
        return {"status": "failed", "error": "OPENROUTER_API_KEY not set", "best_program": None,
                "best_score": None, "artifacts": None, "out_dir": out_dir, "iterations": iterations}

    env = os.environ.copy()
    env["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
    env["OPENAI_API_BASE"] = OPENROUTER_BASE

    # --output is REQUIRED: the controller otherwise defaults output_dir to
    # dirname(initial_program)/openevolve_output, which collides across workers sharing a program.
    cmd = [sys.executable, RUNPY, os.path.abspath(initial_program), os.path.abspath(evaluator),
           "--config", cfg_path, "--output", out_dir, "--iterations", str(int(iterations))]
    if resume_from:
        cmd += ["--checkpoint", os.path.abspath(resume_from)]

    status = "ok"
    logf = open(log_path, "w")
    try:
        proc = subprocess.Popen(cmd, cwd=workdir, env=env, start_new_session=True,
                                stdout=logf, stderr=subprocess.STDOUT)
        start = time.time()
        while proc.poll() is None:
            time.sleep(2)
            if wall_clock_timeout and (time.time() - start) > wall_clock_timeout:
                status = "timeout"
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                time.sleep(3)
                if proc.poll() is None:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                break
        if status == "ok" and proc.returncode not in (0, None):
            status = "failed"
    except Exception as e:
        status = "failed"
        logf.write(f"\n[run_worker] exception: {e}\n")
    finally:
        logf.close()

    return _harvest(out_dir, status, iterations, resume_from is not None, log_path)


def _harvest(out_dir, status, iterations, resumed, log_path):
    best_dir = os.path.join(out_dir, "best")
    info_path = os.path.join(best_dir, "best_program_info.json")
    result = {"status": status, "best_program": None, "best_score": None, "artifacts": None,
              "out_dir": out_dir, "iterations": iterations, "resumed": resumed, "log": log_path}
    if os.path.exists(info_path):
        try:
            info = json.load(open(info_path))
            metrics = info.get("metrics", {}) or {}
            result["best_score"] = metrics.get("combined_score")
            result["metrics"] = metrics
            bp = os.path.join(best_dir, "best_program.py")
            result["best_program"] = bp if os.path.exists(bp) else None
            result["artifacts"] = info.get("artifacts")
        except Exception as e:
            result["error"] = f"harvest failed: {e}"
            if status == "ok":
                result["status"] = "failed"
    else:
        # no best program produced
        if status == "ok":
            result["status"] = "empty"
    return result
