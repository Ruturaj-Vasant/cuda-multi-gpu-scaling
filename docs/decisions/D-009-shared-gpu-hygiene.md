---
status: Accepted
date: 2026-11-21
areas: measurement, data-integrity
touches: analysis/audit.py, analysis/build_all.py, scripts/clean_rerun.sh, scripts/post_node.sh, results/
supersedes: none
decision: "Repeated runs are audited for disagreement, disturbed groups are re-run only on free GPUs with DIRTY marks, and the disturbed cuda2 files are kept but excluded from the analysis by name."
---

# D-009: Shared-GPU hygiene

## Context

The CIMS GPUs are shared and have no job scheduler.
From about 16:35 on 2026-11-21 another user's GPU jobs ran on cuda2, so cuda2's `ef.txt`, `strag.txt` and `suite.txt` include time slices of the other job (`results/README.txt`).

## Decision

- `analysis/audit.py` flags every configuration whose repeats differ by more than 20% (max/min > 1.2).
- `scripts/clean_rerun.sh` re-runs whole groups (`ef`, `strag`, `suite`); each run starts only after 5 seconds with no other GPU process (our own noise jobs, D-008, do not count), and its lines get a `DIRTY,` prefix if another process appears while it runs. Output goes to `*_clean.txt`.
- `scripts/post_node.sh` re-runs cuda2's largest graphs (R-MAT 2^26 and 2^27), each run waiting until no other process uses the GPUs.
- `analysis/build_all.py` prefers a `*_clean.txt` file and skips the files named in `DISTURBED`.
- Disturbed files stay in `results/`, so the record is complete.

## Not built

- Deleting disturbed files.

## Alternatives rejected

- **Using all runs and taking medians.** The disturbed GPU times include another job's time slices, so they measure the other user as well as our program.

## Consequences

- A new result file must pass `analysis/audit.py` before the analysis uses it, and a disturbed file is added to `DISTURBED` rather than deleted.

## Verification

- All files of cuda3 and cuda4 passed the audit, with no configuration whose repeats differ by more than 20% (`results/README.txt`).
