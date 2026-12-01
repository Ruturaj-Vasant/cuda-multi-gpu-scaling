---
status: Accepted
date: 2026-11-21
areas: measurement
touches: tests/commtest.cu, tests/straggler_only.sh, scripts/node_all.sh, scripts/post_node.sh, scripts/clean_rerun.sh
supersedes: none
decision: "Stragglers are made on purpose with 0, 1 or 2 compute-heavy noise jobs on GPU1, and the resulting slowdown sigma is measured separately for the model."
---

# D-008: Straggler tests with a compute-heavy noise job

## Context

The CIMS GPUs are shared, so a GPU slowed by someone else's job is a real case; another user's job did start on cuda2 during the 2026-11-20 tests.
Studying it needs a slowdown that can be made on purpose and repeated.
The noise job was first tested on 2026-11-20 (`docs/notes/TEST_RESULTS.md`, section 4); the PageRank straggler runs followed on 2026-11-21.

## Decision

- `./commtest busy <gpu> <seconds> compute` runs a compute-heavy loop as a separate process on the same GPU.
- PageRank runs on LiveJournal and R-MAT 2^25 with 0, 1 and 2 noise jobs on GPU1 (`noise0`, `noise1`, `noise2`), with `--split` from 0.5 to 0.9 and method `peer` (`scripts/node_all.sh`).
- `scripts/post_node.sh` measures the slowdown sigma of a memory-bound triad on GPU1 alone and under 1 and 2 noise jobs (`results/<host>/sigma.txt`); the model takes it as a per-GPU slowdown factor (`slow` in `analysis/model.py`).

## Not built

- Re-splitting the work during a run (angle C) and tolerating stale data (angle A), both from `docs/notes/CODEX_BRIEF.md`; the notes do not record why they were not taken.

## Alternatives rejected

- **Waiting for real stragglers from other users.** They cannot be repeated or controlled.
- **A memory-heavy noise job.** Tested on 2026-11-20; it gave the same slowdown as the compute job on cuda2 and cuda3 and a larger one on cuda4. Why the compute job was kept is not recorded.

## Consequences

- The noise jobs must be ignored when checking whether a GPU is free (`scripts/clean_rerun.sh` does this, D-009).

## Verification

- 2026-11-20, triad on GPU1: one compute job slowed it 1.69× (cuda2), 1.96× (cuda3), 1.16× (cuda4); two jobs 2.33×, 2.78×, 1.32×; GPU0 stayed unaffected (`docs/notes/TEST_RESULTS.md`, section 4).
