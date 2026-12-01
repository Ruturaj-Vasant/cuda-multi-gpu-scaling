#!/bin/bash
# Graph-size sweep: R-MAT graphs, 1 GPU vs 2 GPUs (4 exchange methods), CPU for smaller sizes.
# Usage: bash sweep_size.sh <datadir> <outfile> "<scales>"
module load cuda-12.6
D=$1; OUT=$2; SCALES=${3:-"16 18 20 22 24 25 26"}
cd ~/p4/pagerank
echo "# $(hostname) $(date)" >> $OUT
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader >> $OUT
for s in $SCALES; do
  G=$D/rmat$s.bin
  [ -f $G ] || ./pagerank gen $s 16 $G >> $OUT.log 2>&1
  CPU=""; [ $s -le 24 ] && CPU="--cpu"
  for rep in 1 2 3; do
    ./pagerank run $G --gpus 1 --iters 30 $CPU 2>&1 | tee -a $OUT.log | grep -E "^CSV|check|error" >> $OUT
    CPU=""
    for m in plain chunk peer p2p; do
      ./pagerank run $G --gpus 2 --iters 30 --method $m 2>&1 | tee -a $OUT.log | grep -E "^CSV|error" >> $OUT
    done
  done
done
echo "# done $(date)" >> $OUT
