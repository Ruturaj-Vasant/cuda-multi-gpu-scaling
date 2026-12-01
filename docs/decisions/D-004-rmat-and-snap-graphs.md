---
status: Accepted
date: 2026-11-21
areas: workloads, data-integrity
touches: pagerank/pagerank.cu, scripts/node_all.sh
supersedes: none
decision: "Synthetic graphs come from an R-MAT generator with Graph500 parameters, scrambled ids and per-thread seeds, run with 48 threads everywhere; real graphs are LiveJournal, roadNet-CA and Friendster from SNAP."
---

# D-004: R-MAT generator and SNAP graphs

## Context

The sweeps change one factor at a time (graph size, edges per vertex), which needs a generator.
Real graphs are needed too, and every machine must run on identical files.

## Decision

- `./pagerank gen <scale> <edges per vertex> <file>`: R-MAT with the Graph500 parameters a = 0.57, b = 0.19, c = 0.19, 2^scale vertices, self loops dropped.
- Vertex ids are scrambled with a fixed-seed shuffle, so high-degree vertices are spread over the id range.
- Each OpenMP thread seeds its own random generator from its thread number, with a static schedule, so the file is identical whenever the thread count is the same; `scripts/node_all.sh` sets `OMP_NUM_THREADS=48`.
- `./pagerank convert` reads SNAP edge lists (text or .gz): soc-LiveJournal1 and roadNet-CA, downloaded by `scripts/node_all.sh`, and Friendster, converted on cuda4.

## Not built

- A generator whose output does not depend on the thread count; the thread count is fixed instead.

## Alternatives rejected

- **Real graphs only.** They cannot sweep one factor while holding the others.
- **Unscrambled R-MAT ids.** High-degree vertices would cluster at low ids, and a contiguous split (D-003) would put them together.

## Consequences

- Any machine that generates graphs must use `OMP_NUM_THREADS=48`, or its files differ.

## Verification

- The md5 sums of `rmat16.bin` and `rmat20.bin` are identical on cuda2 and cuda3 (`results/cuda2/data.log`, `results/cuda3/data.log`).
