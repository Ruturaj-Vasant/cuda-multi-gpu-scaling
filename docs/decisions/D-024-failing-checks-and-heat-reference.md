---
status: Accepted
date: 2026-11-25
areas: testing, tooling
touches: pagerank/pagerank.cu, suite/suite.cu, multinode/mn.cu, scripts/, readme.txt
supersedes: none
decision: "A failed check makes pagerank, suite and mn exit with status 4, launchers record it, heat gets an elementwise CPU check on a fixed 256x256 grid run after the timed run, and setup ends with a device synchronize."
---

# D-024: Failing checks stop or are recorded; elementwise heat check

## Context

An external review (Codex, 2026-11-25) found that a check printing MISMATCH or BAD still returned exit status 0, so a script could not notice a wrong answer.
It also found that heat only printed a checksum, compared across GPU counts by the analysis; a rounded global sum can hide a wrong cell, and `mn heat --check` added no check at all.
The recorded results must not change, and no new performance numbers are collected.

## Decision

- pagerank, suite and mn exit with status 4 when a check fails, after printing their result line unchanged.
  pagerank: the `--cpu` check (L1 error >= 1e-3, MISMATCH). suite: a check field starting with BAD. mn: BAD or `replicas=DIFFER` in the MN line.
- suite heat always runs, after the timed run, the same GPU code path (`heat_sim`: same GPU count, copy method and split) on a fixed 256 x 256 grid for 20 steps, and compares every cell with a CPU run in float; tolerance max |GPU - CPU| <= 1e-5.
  It prints a "heat check vs CPU" line; the SUITE check field stays `checksum=<sum>` when the check passes (the analysis parses that sum) and becomes `BAD(checksum=...;cpu_maxerr=...)` when it fails.
- `mn heat --check` does the same across all machines (every rank runs the small grid, the grid is gathered over the ring, rank 0 compares) and appends `;cpu_maxerr=<e>(OK|BAD)` to the check field, like `cpuL1` for pr.
- `scripts/quick_start.sh` builds into `bin/<host>/` and stops at the first nonzero exit.
  `node_all.sh`, `post_node.sh` and `clean_rerun.sh` set pipefail and append `# FAILED (exit N): <command>` to the result file; the parsers read only CSV, SUITE and RUN lines, so the formats of the recorded files are unchanged.
  The mn launchers already record an empty result as FAILED and keep the MN line with its BAD field.
- Setup ends with `cudaDeviceSynchronize` on every GPU (`sync_devices`) in mn pr, heat, nbody and train and in suite heat and sieve, before the timer starts.
  The new heat check found the bug this fixes: `mn heat --layout 1 --check` failed with a different max error on every run (4.96e-3 to 1.03e-2 on cuda3) while layout 2 passed with 1.19e-7.
  A `cudaMemcpy` from pageable memory can return before its copy has landed, and the legacy default stream it uses is not ordered with the non-blocking streams the kernels run on; with one GPU and no network nothing delayed the first kernel, so an in-flight setup copy could overwrite its first step.
  pagerank.cu already synchronized at the end of setup.

## Not built

- No warm-up was added to the timed paths (review item D5): it would change what the recorded timings mean, and no runs are repeated.
- No check at the timed size: a CPU heat run of 16384^2 cells for 100 steps takes minutes.
- No test-only option to force a failure; the failure path was checked with a scratch build whose tolerance was set to 0.

## Alternatives rejected

- Running the small heat check before the timed run: it would warm the GPUs and change the timed run.
- Putting the CPU error into the suite heat field always (`checksum=...;cpu_maxerr=...`): `analysis/analyze_suite.py` and `analysis/build_all.py` parse the text after `=` as the sum.
- Exit status 1 for a failed check: 1 is already used for usage and CUDA errors, 2 for p2p not supported, 3 for network errors in mn.

## Consequences

- The heat kernel and the timed loop are unchanged (identical SASS); `heat_sim` adds only a peer-access guard so that p2p can be enabled once per process.
- Setup times now include the wait for setup copies that were already started; recorded runs are not repeated.
  Evidence that the recorded results were not affected: the recorded heat checksums agree between 1 and 2 GPUs on the timed grids, and every recorded check passed.
- A new heat run prints one more stdout line before its SUITE line; scripts that grep `^SUITE` are unaffected.

## Verification

On CIMS, from a fresh extraction of the zip, following readme.txt: every check of the quick start and of mn `--check` OK, the new heat checks OK for 1 and 2 GPUs and every copy method, and exit status 4 from scratch builds with the tolerance forced to 0 (results in the merge message).
