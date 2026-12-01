#!/bin/bash
# Benchmark-suite sweep: each program at several sizes, 1 GPU and 2 GPUs (all exchange methods).
# Usage: bash suite_sweep.sh <outfile> [binary]
module load cuda-12.6
OUT=$1; B=${2:-./suite}
cd ~/p4/suite
echo "# suite $(hostname) $(date)" >> $OUT
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader >> $OUT
run() { $B "$@" 2>/dev/null | grep ^SUITE >> $OUT; }
for rep in 1 2 3; do
  for s in 1 4 16 64 256; do run mc $s --gpus 1 --iters 5; run mc $s --gpus 2 --iters 5; done
  for s in 0.1 1 2 4 10; do run sieve $s --gpus 1 --iters 2; run sieve $s --gpus 2 --iters 2; done
  for s in 1024 2048 4096 8192 16384 32768; do
    run heat $s --gpus 1 --iters 100
    for m in plain chunk peer p2p; do run heat $s --gpus 2 --iters 100 --method $m; done
  done
  for s in 16 64 256 1024; do for m in plain chunk; do
    run stream $s --gpus 1 --iters 5 --method $m; run stream $s --gpus 2 --iters 5 --method $m
  done; done
done
echo "# done $(date)" >> $OUT
