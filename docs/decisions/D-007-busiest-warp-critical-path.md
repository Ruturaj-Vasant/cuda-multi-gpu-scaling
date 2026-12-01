---
status: Accepted
date: 2026-11-21
areas: model, kernels
touches: analysis/model.py, analysis/build_all.py, tests/graphstats.cpp, tests/devprobe.cu
supersedes: none
decision: "The PageRank model takes the larger of the throughput time and the busiest warp's critical path, because hub vertices form a serial part that a second GPU cannot shorten."
---

# D-007: Busiest-warp critical path in the model

## Context

The probe-only model underpredicted small and skewed graphs.
The smallest R-MAT graph has a hub vertex with 12,906 in-edges, and one warp walks it alone, 32 edges per step.
Nsight Systems on the smallest graph on the TITAN X showed the PageRank kernel taking 0.29 ms of the 0.35 ms step, with about 450 dependent steps in the busiest warp on one GPU and still about 430 on two (`report/results_text.py`).
This is the serial part of the step in the sense of Amdahl's law.

## Decision

- `tests/graphstats.cpp` computes, for each GPU's part and grid, the critical steps of the busiest warp: the sum over its vertices of `max(1, ceil(in-degree / 32))`.
- `tests/devprobe.cu` measures the time of one 32-edge step when a single warp walks a long row alone, for a table in L2 and one in DRAM.
- `pr_step_spec` in `analysis/model.py` returns `max(throughput time, critical steps × step time)`.

## Not built

- A kernel change that splits hub rows over several warps: this decision changes the model, not the program.

## Alternatives rejected

- **A pure throughput model.** It underpredicts small and skewed graphs, where the busiest warp sets the step time.

## Consequences

- The model still underestimates the smallest graphs, because the probe's single warp runs alone while in the real kernel other warps compete for memory (`report/results_text.py`).
- `graphstats.cpp` also prints the largest in-degree per part, an input of an earlier version.

## Verification

- The accuracy table in the report (Table 5), built from `report/data.json`.
