---
status: Accepted
date: 2026-11-21
areas: measurement, multi-machine
touches: multinode/mn_all.sh, multinode/mn_redo.sh, results/multinode/
supersedes: none
decision: "The full multi-machine experiment was run again in one consistent pass where every run waits until no other user has a GPU process on its machines."
---

# D-016: One clean full multi-machine run

## Context

In the first full run (`results/multinode/mn.txt`) another student's BFS jobs disturbed cuda5.
Ruturaj wanted one consistent run across all machines in the same time window.

## Decision

- `multinode/mn_all.sh` checks `nvidia-smi` on every machine of a configuration before each run, waits up to 30 minutes (checking every 20 seconds), and records any machine still busy in the `RUN,` line.
- The result files:
  - `mn.txt`: the first run, kept, with cuda5 disturbed.
  - `mn_redo.txt`: a partial redo of only the cuda5 runs (`multinode/mn_redo.sh`), stopped.
  - `mn_clean.txt`: the full clean run.

## Not built

- Patching the first run with a cuda5-only redo: it was started and stopped in favour of one consistent run.

## Alternatives rejected

- **Keeping the first run.** cuda5's numbers include another student's jobs.
- **A cuda5-only redo.** It mixes two time windows.

## Consequences

- A clean run takes longer, because it waits for other users.
- The analysis must check the busy-hosts field of every `RUN,` line.

## Verification

- At the time of writing, `results/multinode/` holds `mn.txt`; `mn_clean.txt` was still being produced on CIMS.
