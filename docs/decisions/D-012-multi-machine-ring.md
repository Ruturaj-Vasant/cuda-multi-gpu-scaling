---
status: Accepted
date: 2026-11-21
areas: multi-machine, communication, security
touches: multinode/
supersedes: none
decision: "The multi-machine version runs one process per machine, each driving its own GPUs, linked in a TCP ring through SSH tunnels."
---

# D-012: Multi-machine design

## Context

A CIMS machine has at most two GPUs, so more GPUs means more machines.
Between CIMS machines only port 22 (SSH) is open, and no private key may sit on the shared home (`docs/ARCHITECTURE.md`, "Multi-machine transport").

## Decision

- `multinode/mn.cu` runs PageRank, the heat stencil and Monte Carlo with the same kernels as `pagerank.cu` and `suite.cu`.
- One process per machine drives that machine's GPUs, chosen with `CUDA_VISIBLE_DEVICES`.
- Each process listens on `127.0.0.1:<listen>` and connects to `127.0.0.1:<next>`, the local end of an `ssh -N -L` tunnel to the next machine, so the machines form a ring.
- Sockets use `TCP_NODELAY` and 8 MB buffers.
- `--layout` gives the GPUs per machine in ring order, and `--w` the share of the work of every GPU (D-014).
- `multinode/mnrun.sh` starts every process over `ssh -A` with `BatchMode`, a random base port, and a 30-minute timeout; rank 0 prints the `MN,` result line.

## Not built

- GPU-to-network transfers without the host: the data goes GPU to host to socket.

## Alternatives rejected

- **MPI**, **a relay through the Mac**, and **a new key pair on CIMS**: see `docs/ARCHITECTURE.md`, "Multi-machine transport".

## Consequences

- A run needs a live `ssh -A` session from the Mac.
- Listeners must stay on `127.0.0.1`; only the SSH tunnels cross machines.

## Verification

- `mn` with `--check` checks its results; the runs are in `results/multinode/`.
