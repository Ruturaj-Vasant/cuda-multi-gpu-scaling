---
status: Accepted
date: 2026-11-21
areas: multi-machine, communication
touches: multinode/mn.cu
supersedes: none
decision: "Across machines PageRank exchanges the rank vector by a ring all-gather, heat sends halo rows to its neighbours, and Monte Carlo sends one number."
---

# D-013: Multi-machine exchange per workload

## Context

Each workload needs different data from the other machines every step, and every byte crosses an SSH tunnel.

## Decision

- **PageRank:** each machine owns a byte range of the vector `x`; `ring_allgather` passes the ranges around the ring in N-1 steps, after which every machine has all of `x`. Inside a machine, each GPU's slice goes to pinned host memory first, because the vector must reach the host for the network anyway.
- **Heat:** only the top and bottom rows go to the neighbouring GPUs; inside a machine with `cudaMemcpyPeerAsync`, letting the driver choose the path.
- **Monte Carlo:** one number per step.

## Not built

- Any exchange that sends more than the next step needs.

## Alternatives rejected

- **Direct all-to-all for PageRank.** It needs a tunnel between every pair of machines, N(N-1), against N for a ring.
- **A star through one root (gather, then broadcast).** The root's link carries everything twice and becomes the bottleneck.
- **MPI_Allgather.** MPI cannot get through the firewall.

The ring all-gather sends (N-1)/N of the vector over each link, which is the least any all-gather can send, and needs only one tunnel per machine.

## Consequences

- The network model is a ring model: `T_net(N, B) = (N-1)(alpha + B/beta)` (D-015).

## Verification

- `mn` with `--check`; the network probe (phase A of `multinode/mn_all.sh`) measures the ring all-gather alone.
