---
status: Accepted
date: 2026-11-25
areas: model, multi-machine, report
touches: analysis/rank.py, report/rank_text.py, report/rank_data.json, readme.txt
supersedes: none
decision: "A rank tool lists every CIMS GPU setup for one job ranked by the existing models' predicted time per step, and its rankings are checked against the measured ones."
---

# D-022: Rank tool, every setup ranked by the model

## Context

The models of D-015, D-020 and D-021 predict one setup at a time, and their accuracy is reported per run.
The question a user asks is different: "for this job, which GPUs should I use?".
That needs every possible setup ranked, and a check that the predicted order matches the measured order.

## Decision

- `analysis/rank.py <program> <size>` lists every setup of cuda2 to cuda5: on each machine none, one or all of its GPUs, 53 setups with all four machines.
  Setups are written in the machine order of the measured runs (cuda3, cuda2, cuda5, cuda4), so a measured setup has the same string and, for PageRank, the same vertex cuts.
- It calls the existing models and copies none of them: `mn_analyze.predict` for mc, heat and pr, `mn_train.predict` for train, `mn_nbody.predict` for nbody, with the 1-GPU medians of each analysis's own phase B and its own rule for disturbed repeats.
  A single GPU's time is its measured 1-GPU median, the models' own input.
- Each line gives the predicted time per step, the speedup over the fastest single GPU, a verdict (faster, same within 5%, slower), and the measured median where that setup and split was run, else `-` (NOT MEASURED).
  The 5% band is about the size of the run-to-run differences between identical setups (5.4% between the two splits of 2 TITAN V, which give the same shares).
- `--bw` replaces the fitted link bandwidth; for train it swaps `mn_train.BETA` during the call and restores it, because that module reads a constant.
- `--split model` uses `mn_analyze.model_split` (D-018) and exists only for mc, heat and pr.
- n-body sizes between calibrated sizes use `mn_nbody.t1_at` and print that the 1-GPU times are interpolated; sizes outside the calibrated range are refused.
- A program never run is given by `--t1` (ms per step on each GPU type), `--bytes` and `--pattern`: none (Monte Carlo's `(N-1) alpha`), halo (heat's terms), allgather (n-body's terms), allreduce (training's terms).
- `rank.py validate` ranks, for every measured workload and size, the 4 single GPUs and every measured multi-GPU setup with both splits, and reports top-1 (exact, same shares, same GPUs), one-versus-many, Spearman rank correlation (all candidates and multi-GPU only), and regret (measured time of the predicted best over the measured best).
  It writes `report/rank_data.json`, which `report/rank_text.py` turns into report Section 5.10.

## Not built

- A model-guided split for train, nbody and new programs: D-018 covers the mn_analyze workloads only.
- Ranking by whole-run time (setup of a second GPU, data loading): the models predict time per step.
- Measured times at an emulated link speed: phase E of `mn_extra.txt` has only two setups per speed, so the tool shows no measured column with `--bw`.
- Setups that use GPU1 of a machine without GPU0: the same GPU type, so the same prediction.

## Alternatives rejected

- **One new model in `rank.py` for all programs.** It could drift from the predictions the report already uses; calling the existing functions keeps them equal (checked for all 348 measured multi-GPU cases).
- **Ranking only the 8 measured configurations.** The tool is for setups nobody ran; the validation is the part restricted to measured setups.
- **Top-1 counted only as setup and split together.** On 2 TITAN V the two splits give the same shares, so a "miss" between them is the same run measured twice; the summary reports exact, same-shares and same-GPU top-1 side by side.
- **Spearman over all candidates only.** The single GPUs' predicted time equals their measured time, which lifts the correlation; the multi-GPU-only value is reported too.
- **`--pattern none` as zero exchange.** Every multi-machine step of the measured programs pays at least a small ring step; Monte Carlo's `(N-1) alpha` is the measured case closest to "no exchange".

## Consequences

- A change to `mn_analyze.predict`, `mn_train.predict` or `mn_nbody.predict` changes the rankings; rerun `rank.py validate` after `mn_analyze.py`, and the equality check against the committed predictions must still pass.
- `mn_train.BETA` must stay a module constant, or `rank.py`'s `train_beta` must change with it.
- The machine order cuda3, cuda2, cuda5, cuda4 must match the measured configurations, or measured setups no longer match their strings.

## Verification

- Tool versus committed predictions (`report/mn_data.json`, `results/multinode/train_pred.csv`, `nbody_pred.csv`): all 348 measured multi-GPU cases, largest difference 0.026%, the rounding of the CSV files.
- The tool's picks and regrets equal those in `report/mn_data.json` (`acc.dec`), `report/train_data.json` (`picks`) and `report/nbody_data.json` (`decisions`) for all 23 workloads.
- The new-program path, given mc, heat, nbody and train's own times and bytes, reproduces their predictions within 0.03% on all 53 setups and both splits (`rank_data.json`, `generic`).
- Results (`report/rank_data.json`): top pick within 5% of the measured best in 18 of 23 workloads, exact best (same GPUs and shares) in 18, same GPUs in 19, one-versus-many right in 20; Spearman median 0.976 (lowest 0.828), multi-GPU only 0.961.
