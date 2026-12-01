---
status: Accepted
date: 2026-11-21
areas: communication
touches: pagerank/pagerank.cu, suite/suite.cu, tests/swapprobe.cu, tests/commtest.cu
supersedes: none
decision: "GPUs exchange data by one of four selectable methods: plain staged copy, 4 MB chunked pipeline, cudaMemcpyPeerAsync without peer access, and direct p2p."
---

# D-002: Four GPU-to-GPU copy methods

## Context

No CIMS machine has NVLink.
Direct peer-to-peer (P2P) copies work only on cuda3 and cuda4, where the two GPUs hang off different CPU sockets.
The tests of 2026-11-20 (`docs/notes/TEST_RESULTS.md`, section 3) showed that the fastest two-way swap differs per machine: our chunked copy wins on cuda3 by 1.22×, the driver's copy wins on cuda2 by 1.14× and on cuda4 by 1.38×.
So the copy method is a choice the model must make, not a constant.

## Decision

Selected with `--method`:

- `plain`: copy the whole slice GPU to pinned host memory, then host to the other GPU, ordered by a stream event.
- `chunk`: the same in pieces of `--chunk` bytes (default 4 MB), so the GPU-to-host copy of one piece overlaps the host-to-GPU copy of the one before.
- `peer`: `cudaMemcpyPeerAsync` with peer access not enabled; the driver picks the path.
- `p2p`: `cudaMemcpyPeerAsync` with peer access enabled; the program exits with an error where `cudaDeviceCanAccessPeer` says no (cuda2).

The same methods exist in the suite (`heat`, `stream`) and in `tests/swapprobe.cu`, which measures each one once per machine for the model (D-006).

## Not built

- An automatic per-machine choice inside the program: the model makes that choice from the probes.
- Unified memory (`docs/ARCHITECTURE.md`, "Language").

## Alternatives rejected

- **One fixed method.** No method wins on every machine (see Context).
- **Blocking `cudaMemcpyPeer`.** It serializes with pending work on both devices (`docs/notes/RESEARCH_NOTES.md`, section 5).

## Consequences

- The model needs a measured swap curve per method and per machine.
- The 4 MB default chunk was the best one-way size on cuda3 and cuda4 (12.0 GB/s); cuda2's best was 256 KB (7.57 GB/s), so the chunk size stays a parameter.

## Verification

- One-way, 256 MB, 2026-11-20: chunked is 1.9× faster than plain on cuda3 and cuda4, and 1.25× on cuda2 (`docs/notes/TEST_RESULTS.md`, section 2).
- Every method is included in the CPU check of `results/cuda4/correctness.txt`.
