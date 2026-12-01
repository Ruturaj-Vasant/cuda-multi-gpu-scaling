---
status: Accepted
date: 2026-11-21
areas: model
touches: analysis/model.py, analysis/build_all.py, tests/devprobe.cu, tests/swapprobe.cu, tests/graphstats.cpp, tests/commtest.cu
supersedes: none
decision: "The model predicts step and run time from one-time machine probes and program traits, in a spec version (probes only) and a calib version (plus one 1-GPU run)."
---

# D-006: The analytical model, spec and calib versions

## Context

Slide 23 asks for a model that predicts whether one GPU or more is better from kernel characteristics and GPU specs, stating its inputs, its form, and its accuracy.
The closest prior model, Schaa and Kaeli (IPDPS 2009), needs a reference 1-GPU run, uses no kernel traits, and predates P2P copies and copy-compute overlap (`docs/notes/PROJECT_PLANS.md`, section 3b).

## Decision

`analysis/model.py`:

- One step on N GPUs: `T_N = c0 + max_k W_k / R_k + X_method(bytes swapped per GPU)`.
- A whole run of K steps: `Total_N = S_1 + (N-1) * ctx + K * T_N`; two GPUs pay off when `K > K* = ctx / (T_1 - T_2)`.
- Machine inputs, measured once per machine with no application data: `tests/devprobe.cu` (streaming bandwidth, random-gather cost by table size, warp-per-row cost, launch and sync cost), `tests/swapprobe.cu` (two-way swap time by size, per copy method), and the second-GPU start cost `ctx` from `tests/commtest.cu` (cuda2 0.235 s, cuda3 0.1065 s, cuda4 0.048 s, in `analysis/build_all.py`).
- Program inputs: vertices and edges per GPU, from `tests/graphstats.cpp`, and the suite's printed traits.
- **spec**: compute time from the probes only, without running the program.
- **calib**: compute time from one 1-GPU run of the same input, scaled to each GPU's share.
- Accuracy is reported as per-step error (MAPE), how often the exact best setup is picked, how often the 1-versus-2 choice is right, and the regret (extra time when the pick is not the fastest).

## Not built

- A model fitted by machine learning: the notes do not record it as considered.

## Alternatives rejected

- **Schaa and Kaeli's form alone** (time per element times the elements per GPU, plus PCIe copies). It needs a reference run and has no kernel traits or copy methods; it survives as the calib version's idea.

## Consequences

- Every new machine needs its probes run once before the model can predict for it.
- The model picks the copy method as well as the GPU count, from the measured swap curves.

## Verification

- Accuracy per machine is computed by `analysis/build_all.py` into `report/data.json` and shown in the report's Table 5.
