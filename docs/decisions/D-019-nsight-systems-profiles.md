---
status: Accepted
date: 2026-11-21
areas: measurement
touches: multinode/nsys_cuda4.sh, analysis/nsys_analyze.py, results/nsys/
supersedes: none
decision: "Profiling uses Nsight Systems on cuda4, exported to sqlite, from which a script computes each GPU's kernel, copy and waiting time per step."
---

# D-019: Nsight Systems profiling

## Context

The course asks for profiling to explain the results.
The question is where a multi-GPU step's time goes: computing, copying, or waiting for the other GPU.

## Decision

- `multinode/nsys_cuda4.sh` profiles PageRank on cuda4 (2× GTX TITAN X) on idle GPUs with `nsys profile -t cuda,osrt`, then exports each profile with `nsys export --type sqlite` into `results/nsys/`.
- The profiled cases: R-MAT 2^22 on 1 GPU and on 2 GPUs (plain and p2p), R-MAT 2^16, the 256 edges/vertex graph, and LiveJournal.
- The multi-machine profile runs two `mn` processes on cuda4, one per GPU, linked like two machines and throttled with `--bw 890` (the measured network rate, D-017), with an edge-balanced and a vertex-balanced split. cuda2, cuda3 and cuda5 were lent to the SEC session at the time.
- `analysis/nsys_analyze.py` reads the CUDA activity tables and writes the per-GPU, per-step kernel, copy and waiting times to `report/nsys_data.json` and `report/fig/nsys.png`.

## Not built

- Profiles on other machines: only cuda4 was free.

## Alternatives rejected

- **Screenshots of the nsys GUI.** Not reproducible.
- **Nsight Compute.** Its per-kernel detail does not show the waiting between GPUs.

## Consequences

- The multi-machine profile is two processes on one machine with a throttled link, not two machines; the report must say so.

## Verification

- `results/nsys/log.txt` records the number of other GPU processes before and after the profiles.
