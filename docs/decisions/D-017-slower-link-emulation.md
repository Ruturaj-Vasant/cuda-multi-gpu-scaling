---
status: Accepted
date: 2026-11-21
areas: multi-machine, communication, measurement
touches: multinode/mn.cu, multinode/mn_extra.sh, analysis/mn_analyze.py
supersedes: none
decision: "Slower networks are emulated inside mn with --bw <Mbit/s>, which paces every send in 64 KB pieces so each link carries at most that rate."
---

# D-017: Slower-link emulation

## Context

The project asks when more GPUs pay off on slow links, the case ComputeFabric cares about, but the CIMS network has one speed (about 0.89 Gb/s measured through the SSH tunnels).
Testing the model at other link speeds needs links that are slower on purpose.

## Decision

- `mn --bw <Mbit/s>` sends in pieces of 64 KB and never gets ahead of `start + bytes sent / rate`, so each link carries at most the given rate (`multinode/mn.cu`).
- Phase E of `multinode/mn_extra.sh` runs heat, Monte Carlo and PageRank on 2 and 4 machines at 0 (full speed), 50, 100, 200 and 400 Mbit/s, 3 repeats, with the same idle checks as D-016.
- `analysis/mn_analyze.py` compares each run with the model at that rate.

## Not built

- Emulated latency: only the bandwidth is limited.

## Alternatives rejected

- **Linux traffic control (`tc`/`netem`).** It needs root on CIMS.
- **A real slower network.** None is available between the CIMS machines.
- **Simulating slower links in the model only.** It would not test the model.

## Consequences

- The emulation is a pacing limit, not a real network: the report must say so.
- The pacing applies to every link of the ring equally.

## Verification

- On cuda4, 1 MB at 100 Mbit/s took 84.05 ms against 83.9 ms expected, and at 400 Mbit/s 21.1 ms against 21.0 ms (commit 2779fa2).
- The model predicts the 40 throttled runs with 5.9% mean error (`report/mn_data.json`, `extra.links_mape`).
- Heat 16384 on 2 machines breaks even at 200 Mbit/s (1.01×), where the model put the break-even at 0.22 Gb/s (commit e9e3128).
