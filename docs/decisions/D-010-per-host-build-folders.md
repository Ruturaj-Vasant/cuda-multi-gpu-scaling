---
status: Accepted
date: 2026-11-21
areas: tooling
touches: scripts/, multinode/mn_all.sh, multinode/mnrun.sh
supersedes: none
decision: "Every CIMS machine builds its own binaries in ~/p4/node/<host>/, because on the shared home one machine ran a binary another machine had built for a different GPU."
---

# D-010: Per-host build folders

## Context

All CIMS machines share one NFS home folder.
On 2026-11-20 `tests/run_commtest.sh` compiled `~/p4/tests/commtest` on cuda2, cuda3 and cuda4 at the same moment into the same file, so each machine sometimes ran a binary built for another GPU (`docs/notes/TEST_RESULTS.md`, "Problems during testing").
The symptoms were a triad time of 0.00 ms, a "Permission denied" while the file was being rewritten, and, on cuda4, a noise job that never ran, because the file left behind was built for sm_70 and cuda4 is sm_52.
The cause was found on 2026-11-21.

## Decision

- `scripts/node_all.sh`, `scripts/clean_rerun.sh`, `scripts/post_node.sh` and `multinode/mn_all.sh` build and run in `~/p4/node/<host>/`, with `-arch=native`.
- `multinode/mnrun.sh` runs `~/p4/node/<host>/mn` on each machine.

## Not built

- A single binary for every GPU type: not recorded as considered.

## Alternatives rejected

- **One shared build folder.** It caused the race above.

## Consequences

- Every machine needs its own build after a source change.
- The cuda4 straggler rows of 2026-11-20 were to be re-measured with a cuda4-only binary (`docs/notes/TEST_RESULTS.md`).

## Verification

- Every program checks for launch errors (`CK` and `cudaGetLastError`), which stops a binary built for the wrong GPU.
