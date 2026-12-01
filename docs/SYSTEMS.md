---
summary: "What exists in the project right now: folders, programs, scripts, results, the CIMS machines and data locations, and how to rebuild the report and zip."
touches: pagerank/, suite/, tests/, multinode/, analysis/, report/, scripts/, results/, readme.txt
---

# Systems

What exists in this project right now.
Update this file when the folders, the data flow, the build, or the machines change.
Plans belong in `docs/PRODUCT.md` and `docs/ARCHITECTURE.md`, feature rationale in `docs/decisions/`, and working rules in `AGENTS.md` (see "Where things are written").
When a section grows past about 150 lines, split it into `docs/systems/<area>.md`.

## Current state

The CUDA programs, the single-machine experiments on cuda2, cuda3 and cuda4, the model, and a generated report exist.
The multi-machine experiments are complete (see "Multi-machine results").
There is no automated test suite: each program checks its own result and exits with status 4 when a check fails (D-024).
`readme.txt` says how the grader compiles and runs everything; this file does not repeat it.

| Path | Purpose |
|---|---|
| `pagerank/pagerank.cu` | PageRank on the CPU, 1 GPU or 2 GPUs, with four copy methods; also generates R-MAT graphs and converts SNAP edge lists |
| `pagerank/pagerank_cpu.cpp` | The same PageRank, CPU only (std::thread), for machines without CUDA |
| `pagerank/*.sh` | Size, edges-per-vertex, and straggler sweeps; a queue for cuda4 |
| `suite/suite.cu`, `suite/suite_sweep.sh` | The suite: Monte Carlo option pricing (`mc`), segmented prime sieve (`sieve`), 2D heat stencil (`heat`), host-GPU streaming (`stream`) |
| `tests/linktest.cu` | P2P support, host-GPU and GPU-GPU speed and latency |
| `tests/commtest.cu` | Second-GPU setup cost, chunked and two-way copies, the triad victim kernel, and the `busy` noise job |
| `tests/devprobe.cu`, `tests/swapprobe.cu` | One-time machine probes for the model: bandwidth, random gather, warp steps, launch cost; two-way swap time per copy method |
| `tests/graphstats.cpp` | Graph traits for the model: vertices, edges, largest in-degree, and critical warp steps per split |
| `tests/run_commtest.sh`, `tests/straggler_only.sh` | The 2026-11-20 communication and straggler test runs |
| `multinode/mn.cu` | PageRank, heat, Monte Carlo and data-parallel MLP training (`train`, cuBLAS, ring all-reduce, D-020) on 1 to 7 GPUs across machines, in a TCP ring; `--bw` emulates a slower link (D-017). Both ends of each ring link exchange a magic number with a 5 s timeout and retry, because a random tunnel port once collided with another program on cuda2 and a run hung |
| `multinode/mnrun.sh` | Starts one `mn` process per machine with SSH tunnels between them; `MN_DIR` picks another binary folder (the n-body runs used `MNDIR`, D-021; the two were merged into `MN_DIR` when the branches were integrated); a failed rank stops the others at once, and a tunnel port collision is retried once (D-020) |
| `multinode/mn_train.sh`, `multinode/gpuidle.sh` | The training experiment (check, phase B calibration, phase C timed runs) and the idle rule it shares with the n-body runs (D-020) |
| `multinode/mn.cu` | PageRank, heat, Monte Carlo and all-pairs n-body (D-021) on 1 to 7 GPUs across machines, in a TCP ring; `--bw` emulates a slower link (D-017). Both ends of each ring link exchange a magic number with a 5 s timeout and retry, because a random tunnel port once collided with another program on cuda2 and a run hung |
| `multinode/mnrun.sh` | Starts one `mn` process per machine with SSH tunnels between them |
| `multinode/mn_all.sh` | The complete multi-machine experiment (network probe, single GPUs, 2 to 7 GPUs) |
| `multinode/mn_redo.sh` | A partial redo of the runs that use cuda5; stopped and replaced by the clean full run (D-016) |
| `multinode/mn_extra.sh` | Follow-up runs: the model-guided split (phase D, D-018) and emulated slower links (phase E, D-017) |
| `multinode/plans.txt` | The model-guided split weights per PageRank case, written by `analysis/mn_analyze.py plan` |
| `multinode/nsys_cuda4.sh` | Nsight Systems profiles on cuda4 (D-019) |
| `multinode/mn_nbody.sh` | The n-body blind test (D-021): build in `~/p4/nbody/node/<host>/`, check, 1-GPU calibration, timed runs |
| `multinode/gpuusers.sh` | Prints whether another process uses this machine's GPUs, under the 5% rule of D-021 |
| `scripts/quick_start.sh` | Builds every program into `bin/<host>/` and runs the readme quick start with every check on; stops at the first failure (D-024) |
| `scripts/node_all.sh` | The complete single-machine experiment set on one machine (about 2.5 hours); a run that exits nonzero adds a `# FAILED` line (D-024) |
| `scripts/post_node.sh` | After `node_all.sh`: slowdown under noise jobs, and the cuda2 re-run of the largest graphs |
| `scripts/clean_rerun.sh` | Re-runs disturbed groups, waiting for free GPUs and marking `DIRTY` runs |
| `scripts/fetch_results.sh` | Copies results from CIMS into `results/<host>/` (run from the Mac) |
| `scripts/make_zip.sh` | Builds `rvt2018_project4.zip`, including the rank tool, the machine cards and the report generator, so every readme command runs from the zip |
| `analysis/build_all.py` | Builds every single-machine number and figure of the report |
| `analysis/model.py` | The single-machine model and its accuracy |
| `analysis/mn_analyze.py`, `analysis/graph_cdf.py` | The multi-machine model, its accuracy and figures, and the model-guided split (`plan`); exact vertex cuts per graph |
| `analysis/mn_train.py` | Blind prediction of the training runs from phase B (`predict`), then the comparison with phase C (D-020) |
| `analysis/nsys_analyze.py` | Kernel, copy and waiting time per GPU and step from the Nsight Systems profiles |
| `analysis/audit.py` | Flags configurations whose repeats differ by more than 20% |
| `analysis/analyze_size.py`, `analysis/analyze_suite.py`, `analysis/vizstyle.py` | Result parsers and the figure style |
| `report/` | `make_report.py` (section order, abstract, the kinds-of-work table, conclusions), `text_static.py` (introduction, survey, proposed idea, references), `results_text.py`, `mn_text.py` (machines on a network, slower networks, Nsight appendix), `train_text.py` (training blind test), `nbody_text.py` (n-body blind test), `model_text.py` (Box 1, the model's inputs and the split score in Section 3.4), `hw_figure.py` (Figure 1, the machines, drawn from `results/machines/*.json` on every build), `numbering.py` (every section, figure and table number), `check_numbers.py` (no number changed between two PDFs), `rl.py` (reportlab helpers), `data.json`, `mn_data.json`, `nsys_data.json`, `train_data.json`, `nbody_data.json`, `fig/`, `report.pdf` |
| `analysis/mn_nbody.py` | n-body predictions before the timed runs (`predict`), then measured against the committed predictions |
| `analysis/rank.py` | Rank tool: every setup of cuda2 to cuda5 for one job, ranked by the models' predicted time per step, with the split score S (D-023); `validate` compares predicted and measured rankings (D-022) |
| `scripts/score_machine.sh`, `analysis/machine_card.py` | Machine card of one CIMS host: GPUs, topology, CPU, linktest, devprobe and swapprobe results, the network fit (D-023); `rank.py machines` prints all cards |
| `results/machines/` | One machine card per host, `<host>.json`, and the raw probe output it was built from, `<host>.raw.txt` |
| `report/rank_text.py`, `report/rank_data.json` | Report Section 5.10 (rank tool) and its data, written by `analysis/rank.py validate` |
| `analysis/nsys_analyze.py` | Kernel, copy and waiting time per GPU and step from the Nsight Systems profiles |
| `analysis/audit.py` | Flags configurations whose repeats differ by more than 20% |
| `analysis/analyze_size.py`, `analysis/analyze_suite.py`, `analysis/vizstyle.py` | Result parsers and the figure style |
| `results/` | Raw results per machine; `results/README.txt` lists every file. `results/cuda2/probe2.txt` (both GPUs) and `results/cuda5/probe2.txt` hold the extended probes with single-warp and hub-under-load steps |
| `results/multinode/` | Multi-machine results, `graph_cdf.json`, and in-degree files per graph in `deg/` |
| `results/nsys/` | Nsight Systems profiles exported to sqlite, and `log.txt` |
| `readme.txt` | Build and run instructions for the grader |
| `AGENTS.md` | Agent working agreement; `CLAUDE.md` is a symlink to it |
| `docs/PRODUCT.md` | The research plan |
| `docs/ARCHITECTURE.md` | The architecture plan and the reasons for each choice |
| `docs/agents/` | Task guides for agents, `guide-outlines.md` for guides not written yet, and `background.md` with the reasons behind the working rules |
| `docs/decisions/` | Feature decisions, one file each with a searchable header |
| `docs/notes/` | Planning notes from 2026-11-16 to 11-21, kept as history (including the old `AGENTS_OLD.md`) |
| `docs/papers/` | The course slides (`projects.pdf`) and three reference papers |
| `.agents/skills/` | Codex skills: `simplify`, `performance`, `security-review` |
| `.claude/skills/` | Symlink to the `performance` skill, which Claude Code has no built-in version of |
| `.github/pull_request_template.md` | Pull request description with the review record |

## The CIMS machines

Measured 2026-11-20 with `tests/linktest.cu`, all GPUs idle; the full tables are in `docs/notes/HARDWARE_CIMS.md`.

| Host | GPUs | sm | SMs | Memory per GPU | GPU-to-GPU topology | P2P | GPU-to-GPU best one-way |
|---|---|---|---|---|---|---|---|
| cuda2 | 2× RTX 2080 Ti | 7.5 | 68 | 11 GB | PHB (same CPU socket) | No | 6.2 GB/s (staged) |
| cuda3 | 2× TITAN V | 7.0 | 80 | 12 GB | SYS (different sockets) | Yes | 6.2 GB/s (staged) |
| cuda4 | 2× GTX TITAN X | 5.2 | 24 | 12 GB | SYS (different sockets) | Yes | 11.6 GB/s (driver) |
| cuda5 | 1× RTX 4070 | 8.9 | 46 | 12 GB | - | - | - |

- All links are PCIe 3.0 x16; host-to-GPU runs at about 12 GB/s on every machine.
- The last column is from `linktest`; our own chunked copy through host memory later reached about 12 GB/s one-way on cuda3 and cuda4, and 7.6 GB/s on cuda2 (D-002).
- Software: CUDA modules 11.4, 12.2, 12.4, 12.6, 13.0; `ncu` and `nsys` come with cuda-12.6; MPI modules exist; no NCCL; cuBLAS is present.
- Starting a second GPU costs 48 to 290 ms, and pinning 1 GB of host memory about 0.5 s (`docs/notes/TEST_RESULTS.md`, section 1).
- Logins: `ssh -l rvt2018 <host>.cims.nyu.edu`; the Mac's public key is in `~/.ssh/authorized_keys` on CIMS.

## Data and build locations on CIMS

| Path | Holds |
|---|---|
| `~/p4/` | Source copies used on CIMS (the home folder is NFS, shared by all machines) |
| `~/p4/node/<host>/` | Per-machine binaries and `results/` (D-010) |
| `~/p4/train/`, `~/p4/train/node/<host>/` | Training sources and scripts, and the per-machine `mn` built from them (D-020) |
| `~/p4/mn_results/` | Multi-machine results and `progress.log` |
| `/scratch/rvt2018/p4data/` | Graph files for the single-machine runs |
| `/scratch/rvt2018/mn/` | Graph files for the multi-machine runs |
| `~/p4/nbody/`, `~/p4/nbody/node/<host>/` | Source and per-machine builds for the n-body runs, kept apart from the shared `~/p4/node/` builds (D-021) |

On 2026-11-20, cuda3's `/scratch` was 100% full (161 MB free); a later state is not recorded here.

## Graphs

- R-MAT graphs, generated by `./pagerank gen <scale> <edges per vertex>`: 2^16 to 2^27 vertices with 16 edges per vertex, and 2^22 vertices with 2 to 32 edges per vertex (D-004).
- SNAP graphs: soc-LiveJournal1, roadNet-CA, and Friendster (3.6 G edges; it does not fit on one GPU).

## Multi-machine results

All in `results/multinode/`:

- `mn.txt`: the first full run, kept; another student's jobs disturbed cuda5 (D-016).
- `mn_redo.txt`: a partial cuda5-only redo (43 lines), stopped; kept for the record and not used by the analysis.
- `mn_clean.txt`: the clean full run. 436 `RUN,` lines, every one recording no other user's process on its GPUs; one line is `FAILED` (the run that hung on the port collision), and its redo is in the same file.
- `mn_extra.txt`: 192 runs of phases D and E, every one recording no other user present.
- `train.txt`: the training runs (phases check, B and C, D-020); `train_pred.csv` and `train_breakeven.csv`: the blind predictions, committed before phase C.
- `nbody_check.txt`: the n-body `--check` runs on 1, 2, 4 and 7 GPUs, all OK (D-021).
- `nbody_pred.csv`, `nbody_breakeven.csv`: the n-body predictions, committed before any timed multi-GPU n-body run.
- `nbody.txt`: the n-body calibration (phase B) and timed runs (phase C); the field after the repeat number lists other users' GPU processes under the 5% rule of D-021.

## Rebuilding the report

From the project root on the Mac.
The plain `python3` on the Mac has no numpy, matplotlib or reportlab; run every Python step below as
`uv run --no-project --with numpy --with matplotlib --with reportlab python <script>` (it downloads the three packages from PyPI once).


1. `bash scripts/fetch_results.sh` copies the single-machine results from CIMS (needs open SSH sessions).
2. `python3 analysis/build_all.py` writes `report/data.json` and `report/fig/*.png`.
3. `python3 analysis/mn_analyze.py` (default input `results/multinode/mn_clean.txt`) writes `report/mn_data.json` and `report/fig/mn_*.png`; `python3 analysis/mn_analyze.py plan <results file>` writes `multinode/plans.txt`.
4. `python3 analysis/mn_train.py` (after `predict`, see D-020) writes `report/train_data.json` and `report/fig/train.png`.
4. `python3 analysis/mn_nbody.py` writes `report/nbody_data.json` and `report/fig/mn_nbody.png` from `results/multinode/nbody.txt` and the committed `nbody_pred.csv`.
4. `python3 analysis/rank.py validate` writes `report/rank_data.json` (after step 3, because it checks its predictions against `report/mn_data.json`).
5. `python3 analysis/nsys_analyze.py` writes `report/nsys_data.json` and `report/fig/nsys.png`.
6. `python3 report/make_report.py` writes `report/report.pdf`, including the multi-machine and Nsight sections (`report/mn_text.py`).
   To move a section, figure or table, change `report/numbering.py`; every cross-reference reads its number from there.
   After a rewrite of the text, `python3 report/check_numbers.py <old.pdf> report/report.pdf` (needs pypdf) lists every number of the new PDF that is neither in the old PDF nor in `report/*.json` or `results/machines/*.json`, and counts em dashes.
7. `bash scripts/make_zip.sh` writes `rvt2018_project4.zip`, which includes `multinode/`, all of `analysis/`, the report generator (`report/*.py`, `report/*.json`, `report/fig/`), `results/` (with `results/machines/` and `results/multinode/provenance.txt`) and `scripts/quick_start.sh`.

`readme.txt` explains the passwordless SSH the grader needs for runs across machines.

## External dependencies

- On CIMS: the `cuda-12.6` module, gcc with OpenMP, `curl` for the SNAP downloads.
- On the Mac: Python 3 with numpy, matplotlib, and reportlab.
- SNAP datasets from `https://snap.stanford.edu/data/`.

## Not yet decided

Open choices are listed under "Still open" in `docs/ARCHITECTURE.md`, and agents never decide them on their own.
