#!/bin/bash
# quick_start.sh: build every program for this machine into bin/<host>/ and run the quick start, with every check on.
# Run on a CIMS machine from the extracted folder:   bash scripts/quick_start.sh [data folder, default /scratch/$USER/p4quick]
# Stops at the first command that fails (a check that prints MISMATCH or BAD exits with status 4) and says which one.
# About 3 minutes; the graph (about 300 MB) goes in the data folder, not in the home folder.
source /etc/profile.d/modules.sh; module load cuda-12.6         # before set -u: the module scripts use unset variables
set -euo pipefail
trap 'echo "quick start FAILED (exit $?) at: $BASH_COMMAND" >&2' ERR
cd "$(dirname "$0")/.."
B=bin/$(hostname -s); DATA=${1:-/scratch/$USER/p4quick}
mkdir -p $B $DATA
F="-O3 -std=c++17 -arch=native"
echo "== build into $B"
nvcc $F -Xcompiler -fopenmp -o $B/pagerank pagerank/pagerank.cu
nvcc $F -o $B/suite suite/suite.cu
nvcc $F -Xcompiler -fopenmp -o $B/mn multinode/mn.cu -lcublas -Xlinker -rpath,$CUDA_HOME/lib64
for p in devprobe swapprobe commtest linktest; do nvcc $F -o $B/$p tests/$p.cu; done
g++ -O2 -std=c++17 -o $B/graphstats tests/graphstats.cpp
g++ -O3 -std=c++17 -pthread -o $B/pagerank_cpu pagerank/pagerank_cpu.cpp
NG=$(nvidia-smi -L | wc -l); [ "$NG" -ge 2 ] && NG=2              # cuda5 has one GPU
echo "== GPUs used: $NG; other processes on the GPUs now: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
echo "== PageRank"
[ -f $DATA/g22.bin ] || $B/pagerank gen 22 16 $DATA/g22.bin       # R-MAT graph, 4.2 M vertices, 67 M edges
$B/pagerank run $DATA/g22.bin --gpus 1 --iters 30 --cpu
if [ $NG = 2 ]; then $B/pagerank run $DATA/g22.bin --gpus 2 --iters 30 --method chunk --cpu; fi
echo "== suite"
$B/suite mc 16 --gpus $NG --iters 5
$B/suite sieve 1 --gpus $NG --iters 2
$B/suite heat 8192 --gpus $NG --iters 100 --method peer
$B/suite stream 64 --gpus $NG --iters 5 --method chunk
echo "== mn on this machine, every program with --check"
$B/mn pr $DATA/g22.bin --iters 20 --layout $NG --check
$B/mn heat 4096 --iters 100 --layout $NG --check
$B/mn mc 64 --iters 5 --layout $NG --check
$B/mn train 64 --batch 1000 --iters 20 --layout $NG --check
$B/mn nbody 12000 --iters 10 --layout $NG --check
echo "== quick start OK: every check passed"
