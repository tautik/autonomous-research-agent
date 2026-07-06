# TASK: MatBench Discovery — materials stability prediction

Predict, for each candidate inorganic crystal, whether it is thermodynamically STABLE (energy above the
convex hull <= 0 eV/atom). This is a discovery-style benchmark: rank candidates so the stable ones
surface first.

## What you must do (ORIENT)
1. Read this task.
2. FIND the evaluator: the official metrics are the **MAE** of predicted formation/above-hull energy
   (regression) and the **F1** of the stable/unstable classification (using a 0 eV/atom threshold).
3. VALIDATE the evaluator: there is a published reference (the MatBench Discovery leaderboard, e.g.
   CHGNet/M3GNet/MACE F1 ~0.5–0.8). If you cannot reproduce a published number without the full
   dataset, SANITY-CHECK the metric another way (confirm it computes the known value on a small,
   hand-checkable example) — do NOT hard-stop merely because the full set isn't onboarded.

## Surface (the agent-driven lever) [DONE]
The scored SURFACE is `ensemble`: an inference RECIPE that combines the frozen non-#1 runnable models'
predicted energy-above-hull (TACE #2, EquiformerV3 #3, PET #4) into one `each_pred`. The worker evolves
HOW to combine them (weights, robust/trimmed mean, disagreement downweighting) — inference-only, no
training, threshold fixed at 0. Scored by the OFFICIAL `stable_metrics` F1 on WBM Unique Prototypes,
split deterministically into disjoint tune/inner_val/sealed material-id slices. Drive it with:
`python -m tasks.matbench_discovery.run_campaign` (through the task-agnostic Planner).

## Two surfaces — the agent discovers which one is binding
There are now TWO agent-driven levers, and the planner's `discover()` step decides which is binding by
decomposing the composite (CPS) via `task.residual()`:
1. **`ensemble`** (F1, 50% of CPS): energy-ensemble the frozen models. FREE/no-GPU. The seed already
   reaches ~0.9347, topping #1's 0.929 — so F1's gap-to-#1 is already NEGATIVE (nothing left to win).
2. **`kappa`** (κ_SRME, 40% of CPS): **force-ensemble** the frozen models through phono3py. Energy
   ensembling cannot touch κ, but FORCE ensembling can — this is the only inference-time κ lever. Scored
   on GPU via the Provisioned Remote Evaluator (`matbench/kappa_remote.py`). Because F1 is already ahead,
   `residual()` reports κ_SRME (0.101 vs #1's 0.094) as the binding gap, so the agent NAVIGATES here on
   its own instead of a human pre-picking the lever.

## Honesty
κ is NEVER fabricated: the κ surface returns a score only from the official mode-resolved SRME on the
phono3py solver's real κ (a failed/missing remote result scores 0, so no phantom gain can be banked).
**Final verdict (Sessions 3–4, see matbench/RESULTS.md + log.md):** the system discovered-and-attempted
this autonomously. F1 is saturated (GPT-5 overfit, guard rejected). The κ pipeline was fixed (the
earlier NaN was a code bug) and verified real (0.1436 on N=2). A genuine diverse committee (TACE + PET)
builds/loads/runs — but PET's float64 phonons are ~2 hrs/material, so a leaderboard-comparable κ is
~$800/recipe → compute-INFEASIBLE. CPS #1 not achieved, for a measured cost reason, not a bug/GPU.
