---
status: Accepted
date: 2026-11-21
areas: workloads
touches: suite/
supersedes: none
decision: "The benchmark suite has four programs, mc, sieve, heat and stream, one for each program trait that slide 23 lists."
---

# D-005: The 4-program suite

## Context

Slide 23 of `docs/papers/projects.pdf` asks for a self-built suite with programs of different traits: embarrassingly parallel, heavy sharing inside a block, sharing through global memory, and a lot or little host-device communication.
The plan of 2026-11-18 had five or six programs, B1 to B6 (`docs/notes/PROJECT_PLANS.md`, section 4).

## Decision

`suite/suite.cu`, one program per trait:

- `mc`: Monte Carlo option pricing; embarrassingly parallel, exchanges one number.
- `sieve`: segmented prime sieve, each block holding its segment as a bit-field in shared memory; heavy sharing inside a block.
- `heat`: 2D heat stencil on an N×N grid; sharing through global memory, with halo rows swapped every step by the methods of D-002.
- `stream`: data goes host to GPU to host every step; heavy host-device traffic.

Every program runs the same kernels on 1 or 2 GPUs, split by rows or ranges, and prints one `SUITE,` line with its timings, its traits for the model (memory bytes, flops, GPU exchange bytes, and host bytes per step), and its own check.

## Not built

- From the 2026-11-18 plan: a histogram with global atomics (B4) and last year's MDP value iteration (B6); that plan's cut order was B6, then cuda1, then B5, then B4.
- The plan also listed a tiled 2D convolution (B2); whether it was weighed against the sieve is not recorded.

## Alternatives rejected

- **Five or six programs.** Cut to four, keeping one per slide-23 trait; B4 and B6 were in the plan's cut order.

The sieve was picked for a trait the other three lack: integer work with heavy shared-memory atomics (`atomicOr` on the block's bit-field), no data exchange between GPUs, and an exact self-check against known prime counts.

## Consequences

- A new program must print the same `SUITE,` line, because `analysis/analyze_suite.py` parses it.

## Verification

- The last field of every `SUITE,` line is the program's check; the sieve compares its count with the known prime count for 10^8, 10^9 and 2×10^9 (`suite/suite.cu`).
- The suite files of cuda3 and cuda4 passed the repeat audit (`results/README.txt`); cuda2's first suite file was disturbed (D-009).
