---
status: Accepted
date: 2026-11-21
areas: partitioning, model, multi-machine
touches: analysis/mn_analyze.py, multinode/plans.txt, multinode/mn_extra.sh
supersedes: none
decision: "A model-guided split picks the multi-machine cut points by a coordinate search that minimises the model's step time, compute and network together."
---

# D-018: Model-guided split

## Context

The speed-weighted split (D-014) balances compute only.
On graphs like LiveJournal, equal edges give very unequal vertex counts (D-015), so the network block each machine sends can dominate the step.

## Decision

- `python3 analysis/mn_analyze.py plan <results file>` runs a coordinate search over the cut points (`model_split`): it starts from the speed-weighted split, tries moving each cut by a step (first 5% of the work) in either direction, keeps any move that lowers the model's predicted step time, and halves the step when no move helps, down to 0.01%.
- It writes one `PLAN|graph|config|weights|predicted times` line per PageRank case to `multinode/plans.txt`.
- Phase D of `multinode/mn_extra.sh` runs these weights interleaved with the equal and speed-weighted splits, 3 repeats.

## Not built

- A model-guided split for heat and Monte Carlo: `plans.txt` covers the PageRank runs.

## Alternatives rejected

- **The speed-weighted split.** It gives the fastest machine the biggest network block.
- **A plain vertex-balanced split.** It ignores compute.
- **An exhaustive grid search.** Too many dimensions for 7 GPUs.

## Consequences

- The split is only as good as the model: where the model underestimates hub-bound steps (D-007), the plan can be worse.

## Verification

- LiveJournal on 2 machines: 141.6 ms per step with the best usual split, 92.8 ms with the model-guided split, predicted 93.6 ms (commit e9e3128).
- Elsewhere within a few percent of the best usual split; one case is 14% worse: the 256 edges/vertex graph on 4 machines (7 GPUs), 54.7 ms against 48.2 ms with the equal split, because of the hub-warp limit (`report/mn_data.json`, `extra.split`).
