# When does a second GPU pay off?

Multi-GPU scaling on commodity machines (consumer GPUs, PCIe without NVLink, 1 Gb/s Ethernet between machines), and a small analytical model that predicts, before you run a program, whether more GPUs will make it faster.

CUDA C++ · cuBLAS · Nsight Systems · Python (analysis and model) · 4 machines, 7 GPUs, 4 GPU generations (Maxwell, Volta, Turing, Ada)

**Report:** [report/report.pdf](report/report.pdf)

## The question

Splitting a program across GPUs adds work a single GPU never does: starting the extra GPUs, exchanging data every step, and waiting for the slowest GPU (the straggler). Whether that pays depends on how the program communicates and on the link between the GPUs. Teams usually find out by trial and error. This project measures it and predicts it.

## What I built

- **Seven GPU programs** chosen by how they communicate: Monte Carlo option pricing (independent), a heat stencil (neighbour exchange), PageRank and n-body (all-to-all), data-parallel MLP training (all-reduce), a prime sieve and a streaming kernel.
- **Four GPU-to-GPU copy methods** for machines without NVLink: staged through the host, chunked and pipelined, `cudaMemcpyPeer`, and direct peer-to-peer.
- **Hardware probes** run once per machine: link bandwidth and latency, random-gather bandwidth, kernel launch cost, two-way swap time against message size.
- **A multi-machine version** on 1 to 7 GPUs across 4 machines, joined in a TCP ring, with link slowdown emulation to test slower networks.
- **An analytical model** that takes only program traits and the one-time probes, and predicts time per step, the best number of GPUs, and how to split the work across unequal GPUs.
- **Blind tests:** predictions committed to git before the timed runs, then compared ([results/multinode/](results/multinode/)).

## Results

| | |
|---|---|
| Two GPUs in one machine, PageRank | up to **1.96×** per step on large graphs; **slower** than one GPU on small ones (0.88–0.92×) |
| Model, one machine, no run of the program | time per step within **27%** mean error (**10%** after one single-GPU run); picks one vs. two GPUs correctly in **100%** of cases |
| Model, up to 7 GPUs on 4 machines | time per step within **13%** error; finds a split that makes PageRank on LiveJournal **34% faster** on two machines |
| Break-even network speed | the slowest link at which more machines still pay, per program (8 Mb/s for Monte Carlo up to 222 Mb/s for the stencil), confirmed on slowed links within **6%** |
| Blind tests | neural-network training predicted within **4%**, n-body within **13%**; "do more GPUs pay?" called correctly in **174 of 176** and **55 of 60** cases |

Some common advice turned out wrong on these machines. A direct peer-to-peer copy can be no faster than going through host memory, and identical topologies gave opposite peer-to-peer results. An even split of the edges is not an even split of the work, and it can be twice as slow as the best split when one GPU is shared with another job.

![Speedup over the fastest single GPU as GPUs and machines are added](report/fig/mn_scaling.png)

*Speedup over the fastest single GPU as GPUs and machines are added. Programs that exchange little per unit of work (Monte Carlo, the large stencil) gain; PageRank always loses to one fast GPU over 1 Gb/s Ethernet.*

![Predicted versus measured time per step](report/fig/accuracy.png)

*Single-machine model: predicted versus measured time per step for every PageRank and suite run, across three GPU generations.*

## Repository layout

| Path | What it holds |
|---|---|
| `pagerank/pagerank.cu` | PageRank on CPU, 1 GPU and 2 GPUs, with the four copy methods |
| `suite/suite.cu` | Benchmark suite: Monte Carlo, prime sieve, heat stencil, streaming |
| `multinode/mn.cu` | PageRank, stencil, Monte Carlo, MLP training and n-body on 1–7 GPUs across machines |
| `tests/` | Hardware and link probes that feed the model |
| `analysis/` | The model, its accuracy, the blind-test checks, and a tool that ranks GPU setups for a job |
| `results/` | Every raw measurement, including Nsight Systems profiles |
| `report/` | The report generator and the PDF |
| `docs/` | Architecture, current state, and one design-decision record per feature (`docs/decisions/`) |

## Build and run

Needs the CUDA toolkit (12.x) and gcc. Full instructions, the quick start (about 3 minutes) and the experiment scripts are in [readme.txt](readme.txt).

```bash
B=bin/$(hostname -s); mkdir -p $B
nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o $B/pagerank pagerank/pagerank.cu
$B/pagerank gen 22 16 /tmp/g22.bin                              # R-MAT graph, 4.2 M vertices, 67 M edges
$B/pagerank run /tmp/g22.bin --gpus 2 --iters 30 --method chunk --cpu   # 2 GPUs, checked against the CPU
```

Every program checks its result against a CPU (or single-GPU) reference and exits with status 4 on a mismatch.

## Context

Individual project for *GPUs: Architecture and Programming* at NYU Courant (Fall 2026), run on the department's CUDA servers. Comments tagged `D-NNN` refer to the decision records in `docs/decisions/`; some of those cite planning notes that are not part of this repository.
