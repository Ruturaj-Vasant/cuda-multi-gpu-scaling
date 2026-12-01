---
status: Accepted
date: 2026-11-21
areas: kernels, workloads, partitioning
touches: pagerank/
supersedes: none
decision: "PageRank runs in pull form on a CSR graph with one warp per vertex, and the same kernels serve 1 and 2 GPUs."
---

# D-001: PageRank in pull form, one warp per vertex, same kernels for 1 and 2 GPUs

## Context

The main application needed a real GPU-to-GPU exchange every step, and a fair comparison between 1 and 2 GPUs.
Last year's project with the same title compared a 1-GPU program and a 2-GPU program that were different algorithms on different inputs (`docs/notes/PROJECT_PLANS.md`, section 3), so its speedup was not a speedup.

## Decision

- Pull form: `r_new[v] = (1-d)/n + d * (sum over in-edges u->v of r[u]/outdeg[u] + D/n)`, with `d = 0.85` and the dangling mass `D` spread evenly (`pagerank/pagerank.cu`, top comment).
- The graph file is a pull CSR: row pointers over each vertex's in-edges, the source of each edge, and the out-degree of each vertex.
- `pull_kernel`: one warp per vertex; the 32 lanes stride over the in-edges, read `x` through `__ldg`, and add up with a warp shuffle reduction. The grid is 8 blocks of 256 threads per SM.
- `post_kernel`: computes `x = r/outdeg` for the GPU's own vertices and per-block sums of the dangling mass and the L1 change, which are copied to pinned host memory.
- Each GPU owns one contiguous range of vertices and keeps a full copy of `x`; after each step the GPUs swap their slices of `x` (D-002).
- The run has a fixed number of steps (`--iters`), so every configuration does the same work.
- A CPU reference in double precision with OpenMP (`--cpu`) checks the GPU result.

## Not built

- A stop-on-convergence rule: a fixed step count keeps 1-GPU and 2-GPU runs doing the same work.
- Other kernel layouts, such as one thread per vertex or a push form with atomics, are not recorded as considered.

## Alternatives rejected

- **Separate 1-GPU and 2-GPU programs.** That is what made last year's comparison unfair.
- **Unified memory for the shared vector.** It hides the data movement the project studies (`docs/ARCHITECTURE.md`, "Language").

## Consequences

- A kernel change must keep the 1-GPU and 2-GPU paths identical.
- A hub vertex is walked by one warp alone, which creates a serial part (D-007).
- `x` is replicated on every GPU, so GPU memory limits the graph size: Friendster (3.6 G edges) runs out of memory on one GPU on cuda4 (`results/cuda4/friendster.txt`).

## Verification

- `--cpu` prints `check vs CPU: L1 error ... -> OK` when the L1 error is below 1e-3.
- `results/cuda4/correctness.txt`: 30 checks over 5 graphs, all OK, none MISMATCH (for example rmat16, L1 error 5.5e-08).
