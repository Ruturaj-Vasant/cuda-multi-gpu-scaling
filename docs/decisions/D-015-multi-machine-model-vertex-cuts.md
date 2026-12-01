---
status: Accepted
date: 2026-11-21
areas: model, multi-machine
touches: analysis/mn_analyze.py, analysis/graph_cdf.py, results/multinode/
supersedes: none
decision: "The multi-machine model takes each GPU's vertex count from the exact edge-to-vertex cut of each graph, because edge-balanced splits are far from vertex-balanced on real graphs."
---

# D-015: Multi-machine model with exact vertex cuts

## Context

The exchange size and the per-vertex work follow the vertices, while the split follows the edges (D-003).
On LiveJournal an equal 2-way edge split gives 0.79 M and 4.05 M vertices (5.1×), and a 4-way split 0.29 M to 3.13 M (10.7×); the R-MAT graphs stay within 1.1× (computed from `results/multinode/graph_cdf.json`).

## Decision

- `analysis/graph_cdf.py` stores, for each graph, the vertex index at every 1/10000 of the edges, using the same `lower_bound` rule as the code.
- `vcut` in `analysis/mn_analyze.py` interpolates it to find each GPU's vertices for any shares.
- One step: `T = max_k t1[type_k] * s_k * (1 + d2h) + T_exchange + T_local`, from the single-GPU times of phase B (D-014).
- Network: `T_net(N, B) = (N-1)(alpha + B/beta)`, fitted on relative error so small messages count as much as big ones. The plain fit gave alpha 862 µs; the relative fit gives alpha 388 µs and beta 108.8 MB/s (`report/mn_data.json`).
- The model picks the GPUs and the split before anything runs on more than one GPU.

## Not built

- A probe-only version for multi-machine runs: the model starts from measured single-GPU times.

## Alternatives rejected

- **Vertices split like the edges.** Off by 5× on LiveJournal.
- **A plain least-squares network fit.** The large messages dominate it, and it gave alpha 862 µs against 388 µs.

## Consequences

- A new graph needs its entry in `graph_cdf.json`, made where the graph files are.

## Verification

- `python3 analysis/mn_analyze.py <results file>` prints the fitted network and the model's accuracy, and writes `report/mn_data.json`.
