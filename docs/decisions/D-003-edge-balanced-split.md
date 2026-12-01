---
status: Accepted
date: 2026-11-21
areas: partitioning
touches: pagerank/pagerank.cu, multinode/mn.cu
supersedes: none
decision: "By default each GPU gets a contiguous vertex range holding an equal share of the in-edges; --split F gives GPU0 a chosen share instead."
---

# D-003: Split by balanced in-edges, plus --split F

## Context

In pull-form PageRank the work per step follows the in-edges, so equal vertex counts would give unequal work on skewed graphs.
The straggler experiments also need uneven shares on purpose (D-008).

## Decision

- The cut between GPUs is `lower_bound(row_pointers, F * m)`, with `F = k/N` by default (`pagerank/pagerank.cu`, setup).
- `--split F` (2 GPUs) gives GPU0 the share `F` of the edges.
- Ranges are contiguous, so each GPU's slice of `x` is one block to send.
- `multinode/mn.cu` uses the same rule, with shares from `--w` (D-014).

## Not built

- Re-splitting the work during a run, as GPU speeds change: it was candidate angle C in `docs/notes/CODEX_BRIEF.md`; the notes do not record why it was not taken.

## Alternatives rejected

- **Equal vertex counts.** The work per step follows the edges, so skewed graphs would be uneven.

## Consequences

- Equal edges do not mean equal vertices: on LiveJournal the 2-way split gives 0.79 M and 4.05 M vertices, which changes the exchange size and the per-vertex cost (D-015).
- A hub vertex always stays whole on one GPU (D-007).

## Verification

- Each run prints the vertices and edges per GPU; Friendster splits as 50.0% and 50.0% of the edges, with 43.3 M and 81.5 M vertices (`results/cuda4/friendster.txt`).
