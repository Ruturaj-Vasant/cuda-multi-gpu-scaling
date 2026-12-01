---
summary: "How the project is built: the parts and where each runs, the rules between them, the layout, and the reasons for each choice with rejected options."
touches: pagerank/, suite/, tests/, multinode/, analysis/, report/, scripts/, results/
---

# Architecture

How this project is built, and why each part was chosen.
This is a living plan: edit it as the design changes, and let git history record how it changed.
What the project is for is in `docs/PRODUCT.md`, and what exists today is in `docs/SYSTEMS.md`.
Why a feature was built the way it was is in `docs/decisions/`.

Status: built, last meaningful update 2026-11-21.
Anything still undecided is under "Still open" at the end, and stays open until the user decides.

## The parts and where they run

| Part | Built with | Runs on |
|---|---|---|
| GPU programs: PageRank, the suite, the probes, the multi-machine program | CUDA C++ (CUDA 12.6), gcc, OpenMP | CIMS cuda2 to cuda5, built on each machine |
| Experiment scripts | bash | CIMS; the multi-machine runs start on cuda4 after `ssh -A` |
| Raw results | text files with `CSV,`, `SUITE,` and `MN,` lines | Written on CIMS, copied to `results/` on the Mac |
| Analysis and model | Python 3, numpy, matplotlib | The Mac (any machine with Python 3) |
| Report | Python 3, reportlab | The Mac |
| Submission zip | `scripts/make_zip.sh` | The Mac |

## Rules between the parts

- The GPU programs and experiment scripts are the only parts that touch a GPU, and they run only on CIMS.
- Each program prints its own correctness check next to its timings, so a result line never comes without its check.
- The analysis reads only `results/`, and writes `report/data.json`, `report/mn_data.json`, `report/nsys_data.json`, and the figures in `report/fig/`.
- The report takes every number from those JSON files and never types a number by hand (D-011).
- Results disturbed by other users' jobs are kept in `results/` but left out of the analysis by name (D-009).
- No private key is ever stored on CIMS; machines log into each other only through the Mac's forwarded SSH agent (see "Multi-machine transport" below).

## Repository layout

| Folder | Holds |
|---|---|
| `pagerank/` | The main application and its sweep scripts |
| `suite/` | The 4-program benchmark suite |
| `tests/` | Link tests, hardware probes, the noise job, and the graph-traits tool |
| `multinode/` | The multi-machine program and its run scripts |
| `analysis/` | Summaries, the model, its accuracy, and the figures |
| `report/` | The report generator, its data, figures, and `report.pdf` |
| `results/` | Raw results, one folder per machine, plus `multinode/` |
| `scripts/` | Whole-machine experiment runs, clean re-runs, fetching results, and the zip |
| `docs/` | This documentation; `docs/notes/` and `docs/papers/` are history and sources |

## Build order

The order the parts were built in (from `docs/notes/` and file dates):

1. Link tests and the communication and straggler tests (`tests/linktest.cu`, `tests/commtest.cu`), 2026-11-20.
2. PageRank with four copy methods, R-MAT and SNAP graphs, 2026-11-21.
3. The suite, the hardware probes, and the whole-machine experiment script, 2026-11-21.
4. The model, the shared-GPU hygiene scripts, and the generated report, 2026-11-21.
5. The multi-machine program, its model, and the clean full run, 2026-11-21.
6. Emulated slower links, the model-guided split, and Nsight Systems profiles, 2026-11-21 (D-017 to D-019).

## Choices and why

Each choice records what was picked, why, and what was rejected, so a later reader, person or agent, can tell what they would be undoing.
Change a choice by editing its entry and saying why; git history keeps the old version.
Write the date any outside fact (a software version, a limit) was checked, because those change.

### Language: CUDA C++ only

- **Why.** The course requires software that is present on CIMS (slide 7). CUDA, gcc and OpenMP are there. Writing the copies by hand also lets the project measure every byte moved.
- **Rejected: NCCL.** Not installed on CIMS (checked 2026-11-20, `docs/notes/HARDWARE_CIMS.md`).
- **Rejected: PyTorch.** Not on CIMS. Earlier notes also doubted that framework code alone would meet the course's CUDA expectations (`docs/notes/BRAINSTORM.md`).
- **Rejected: unified memory as the main data path.** It hides data movement; last year's project with the same title got its gain from unified memory rather than from the second GPU (`docs/notes/RESEARCH_NOTES.md`, section 2).
- **Cost of this choice.** Every exchange and every multi-machine message is hand-written code that needs its own correctness check.

### Toolkit: CUDA 12.6

- **Why.** CIMS has CUDA 11.4, 12.2, 12.4, 12.6 and 13.0 (checked 2026-11-20). 12.6 is the newest that still builds for sm_52 (cuda4) and sm_70 (cuda3), and it was already used on cuda2 in Lab 3. `ncu` and `nsys` come with it.
- **Rejected: CUDA 13.0.** It dropped sm_52 and sm_70, so it cannot build for cuda3 and cuda4.
- **Rejected: CUDA 11.x for cuda1.** Only cuda1's Kepler GPUs (sm_35) would need it, and cuda1 was left out (`docs/PRODUCT.md`, "Not planned for now").
- **Cost of this choice.** Every shell on CIMS must run `module load cuda-12.6` first.

### Hardware: the CIMS machines cuda2 to cuda5

- **Why.** Prof. Zahran grades on CIMS and cannot check work spread over laptops (`docs/notes/PROFESSOR_FEEDBACK.md`). The machines give four GPU generations: cuda2 has 2× RTX 2080 Ti, cuda3 has 2× TITAN V, cuda4 has 2× GTX TITAN X, and cuda5 has 1× RTX 4070. All are PCIe 3, with no NVLink. The measured details are in `docs/SYSTEMS.md`.
- **Rejected: laptops and home clusters.** The grader cannot run them.
- **Rejected: NYU HPC (Torch) and HPC Burst.** Access needs a faculty sponsor and an approved allocation, with no published turnaround (`docs/notes/RESEARCH_NOTES.md`, section 1).
- **Rejected: cuda1.** Kepler GPUs are not supported by CUDA 12.
- **Cost of this choice.** The GPUs are shared with other students, so runs can be disturbed (D-009), and at most 2 GPUs sit in one machine, so more GPUs means more machines.

### Main application: PageRank, plus a 4-program suite

- **Why.**
  - Every step exchanges the whole rank vector between the GPUs, which suits the project's focus on communication (`pagerank/pagerank.cu`).
  - The problem size runs from tiny graphs up to graphs that do not fit on one GPU (Friendster, 3.6 G edges).
  - Real graphs exist (SNAP).
  - Skewed degrees create a measurable serial part, the busiest warp (D-007).
  - It has a real-life meaning: ranking web pages and people in social networks.
  - The suite covers the four program traits slide 23 lists (D-005).
- **Rejected: a Jacobi solver or stencil as the main application.** Lab 3 already was a CUDA Jacobi solver, and Ruturaj asked how the project would differ from it; Jacobi-style halo exchange is also the standard multi-GPU sample. A stencil still appears, as the suite's `heat`.
- **Rejected: sorting.** Too simple, and it is the topic of the Tanasic paper the professor gave.
- **Rejected: N-body and MNIST.** Too simple; N-body is also banned as a Project 1 application.
- **Rejected: training an 8B LLM.** It needs far more GPU memory than CIMS has (`docs/PRODUCT.md`, "Not planned for now").
- **Rejected: ML training with PyTorch DDP.** PyTorch is not on CIMS (see "Language").
- **Rejected: last year's MDP value iteration, redone fairly.** It was optional item B6 and first in the cut order (`docs/notes/PROJECT_PLANS.md`, section 4).
- **Cost of this choice.** PageRank's irregular work makes the model harder: hub vertices create a serial part (D-007).

### Blind-test workload: data-parallel MLP training in mn (added 2026-11-24)

- **Why.** The multi-machine model had only been tested on the programs it was built from; a program it has never seen, predicted before any multi-GPU run, tests whether it generalises. Training answers the common question "train on one GPU or spread it?" (D-020).
- **Why hand-written CUDA plus cuBLAS.** cuBLAS ships with the CUDA 12.6 toolkit on CIMS (checked 2026-11-24, `/usr/local/stow/cuda-12.6/lib64`), so the course rule on CIMS software holds, and its SGEMM makes the compute as fast as a real framework's, which is what the compute-to-network ratio depends on.
- **Rejected: PyTorch DDP and NCCL.** Not on CIMS (see "Language").
- **Rejected: MNIST or another real dataset.** Downloads and data loading add a factor the model does not cover; seeded synthetic data made on the GPU keep the step time pure compute plus exchange.
- **Cost of this choice.** Every `mn` build links cuBLAS, and only a small MLP is trained: the result is time per step, not accuracy.

### Analysis: Python 3, numpy and matplotlib

- **Why.** The analysis needs only parsing, medians, a few fits, and plots.
- **Rejected options.** None recorded.
- **Cost of this choice.** Rebuilding the figures needs numpy and matplotlib on the machine that runs the analysis (`readme.txt`).

### Report: generated with reportlab

- **Why.** `report/rl.py` was reused from Lab 3, and generating the PDF from `report/data.json` keeps every number in the text equal to the measurements (D-011).
- **Rejected options.** None recorded.
- **Cost of this choice.** Text changes are made in Python files (`report/text_static.py`, `report/results_text.py`), not in a word processor.

### Multi-machine transport: TCP through SSH tunnels

- **Why.** Between CIMS machines the firewall blocks every port except 22 (SSH). Each machine's process talks to the next one through an SSH tunnel, so data goes machine to machine directly (D-012). Chosen 2026-11-21.
- **Rejected: MPI.** MPI modules exist on CIMS, but MPI needs open ports between the machines, which the firewall blocks.
- **Rejected: relaying through the Mac.** Slow, and it would measure the home internet connection instead of the CIMS network.
- **Rejected: a new key pair on CIMS.** The private key would sit on the shared NFS home.
- **Chosen login method.** The Mac's public key is in `~/.ssh/authorized_keys` on CIMS, and the runs start from a session opened with SSH agent forwarding (`ssh -A`), so the machines can log into each other without a private key on CIMS.
- **Cost of this choice.** A multi-machine run needs a live `ssh -A` session from the Mac, and TCP through SSH adds encryption cost to every message.

## Still open

- Whether the grader can run the multi-machine part, which needs passwordless SSH between the CIMS machines (`docs/PRODUCT.md`, "Open questions").
- Whether to keep reference [1], Schaa and Kaeli 2009 (`docs/PRODUCT.md`, "Open questions").
