#!/bin/bash
# Straggler test: GPU1 is shared with 0, 1 or 2 noise jobs. For each case run
# 1 GPU (GPU0 alone) and 2 GPUs with GPU0 taking 50..90% of the edges.
# Usage: bash straggler.sh <graph.bin> <outfile> [method]
module load cuda-12.6
G=$1; OUT=$2; M=${3:-peer}
cd ~/p4/pagerank
echo "# straggler $(hostname) $(date) graph=$G method=$M" >> $OUT
run_set() {   # $1 = label
  for rep in 1 2; do
    ./pagerank run $G --gpus 1 --iters 30 | grep ^CSV | sed "s/^CSV/CSV,$1/" >> $OUT
    for f in 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.9; do
      ./pagerank run $G --gpus 2 --iters 30 --method $M --split $f | grep ^CSV | sed "s/^CSV/CSV,$1/" >> $OUT
    done
  done
}
run_set noise0
../tests/commtest busy 1 100000 compute & N1=$!; sleep 3
run_set noise1
../tests/commtest busy 1 100000 compute & N2=$!; sleep 3
run_set noise2
kill $N1 $N2; wait $N1 $N2 2>/dev/null
echo "# done $(date)" >> $OUT
