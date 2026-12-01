---
status: Accepted
date: 2026-11-25
areas: model, measurement, tooling, report
touches: scripts/score_machine.sh, analysis/machine_card.py, analysis/rank.py, results/machines/, report/rank_text.py, report/rank_data.json, readme.txt
supersedes: none
decision: "A one-command machine card records each CIMS host's GPUs, topology, CPU and probe results as JSON, and the rank tool prints a split score S with the N/(N-1) rule, stated as exact only for equal GPUs and an even split."
---

# D-023: Machine cards and the split score

## Context

The rank tool (D-022) answers "which GPUs for this job", but a reader also asks "what is on each machine" and "is there a quick rule of thumb".
The hardware facts were spread over `docs/SYSTEMS.md`, `results/<host>/link.txt`, `probe*.txt` and `swap.txt`, from runs on different days, and cuda5 had no link or swap probe.
A hardware diagram for the report needs them in one machine-readable place.
D-022 is accepted and merged, so this is a new decision rather than an edit of it.

## Decision

- `bash scripts/score_machine.sh`, run on a CIMS host from the repository root, builds the existing probes (`tests/linktest.cu`, `tests/devprobe.cu`, `tests/swapprobe.cu`) in `~/p4/rank/node/<host>` (never the shared `~/p4/node`, D-010).
  It waits until no process uses a GPU of the host (up to 10 minutes, then it writes nothing, D-009), and records the processes before and after.
  It runs `nvidia-smi --query-gpu`, `nvidia-smi topo -m` and `topo -p2p r`, `lscpu`, linktest, devprobe on GPU0 only, and swapprobe on hosts with 2 GPUs; under a minute per host.
- The raw output is kept as `results/machines/<host>.raw.txt`; `analysis/machine_card.py` (standard library only, so it runs on CIMS) turns it into `results/machines/<host>.json`.
  A value the raw file does not have is `null`.
- The network entry of every card is the single fit of `report/mn_data.json` (alpha 470 us, beta 111.4 MB/s), marked `per_host: false`.
- `python3 analysis/rank.py machines` prints the cards as one table; a host without a card prints `NOT MEASURED`.
- Split score: for every multi-GPU setup `rank.py` prints `S = t1(fastest GPU of the setup) / (predicted exchange + local copies per step)`, using each model's own exchange and local terms, and `N/(N-1)`.
  For N equal GPUs and an even split, `T1/N + X < T1` exactly when `S > N/(N-1)`.
  The output and the report say that the rule is exact only for that case and that otherwise the full prediction decides; such setups are marked `*`.
- `rank.py validate` adds, per workload, S of the measured best setup across machines (`best_multi_machine` in `report/rank_data.json`), and checks the rule against the full model and the measurements on all one-type setups (`rule`).

## Not built

- A per-host network probe (`mn` ring between this host and a neighbour): it needs agent forwarding between hosts and other machines' GPUs, which the one-command, one-host card cannot assume; the measured fit for all machines is used and labelled as such.
- devprobe on GPU1: the two GPUs of a host are the same type, and the existing `results/<host>/probe.txt` already holds both.
- The rule for unequal GPUs or splits: there is no single threshold, so the full prediction decides.

## Alternatives rejected

- **Reading the old result files into cards.** They come from different days and cuda5 had no link probe; one fresh, short run per host gives the same probes under the same conditions.
- **Writing the card in the shell script.** Parsing in a Python file keeps the script short and lets the card be rebuilt from the raw file on the Mac.
- **Using S as the verdict.** For mixed setups it misleads (3 workloads have S above N/(N-1) on their best setup across machines and still lose), so it is printed beside the full prediction, not instead of it.

## Consequences

- The cards are a snapshot; rerun the script after a hardware or driver change.
- A field renamed in `machine_card.py` must be renamed in `rank.py machines` and in whatever draws the hardware diagram.

## Verification

- Cards of cuda3, cuda4 and cuda5 written on 2026-11-25 with no other process on their GPUs before or after; cuda3's linktest matches `results/cuda3/link.txt` from 2026-11-20 (peer 5.87 GB/s both times).
- The rule agrees with the full model on all 69 one-type even-split setups across the 23 workloads, and with the measurement on all 23 that were run (`rank.py validate`).
