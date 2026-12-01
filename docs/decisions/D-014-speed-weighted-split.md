---
status: Accepted
date: 2026-11-21
areas: partitioning, multi-machine
touches: multinode/mn_all.sh, multinode/mn.cu, analysis/mn_analyze.py
supersedes: none
decision: "Multi-machine runs split the work in proportion to each GPU type's measured single-GPU speed on that workload, with the equal split run as the baseline."
---

# D-014: Speed-weighted split

## Context

The machines hold four GPU generations of very different speed.
With an equal split the slowest GPU sets the pace of every step.

## Decision

- Phase B of `multinode/mn_all.sh` runs every workload on one GPU of each type, three times.
- The weight of a GPU is `1000 / median single-GPU time` for that workload on its type, passed to `mn` as `--w`; the cut uses the rule of D-003.
- Phase C runs every configuration with both `even` and `speed` splits, and `analysis/mn_analyze.py` compares them.

## Not built

- Weights from datasheet numbers: the weights come from measured runs.

## Alternatives rejected

- **An equal split only.** The slowest GPU becomes a straggler; it stays as the baseline to compare against.

## Consequences

- The weights depend on the phase B runs in the same output file, and a GPU type's speed is measured per workload.

## Verification

- `analysis/mn_analyze.py` plots the time with the equal split over the time with the speed-weighted split for all 7 GPUs.
