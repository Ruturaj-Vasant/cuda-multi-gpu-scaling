#!/bin/bash
# After node_all.sh: (1) slowdown sigma of GPU1 with 0/1/2 noise jobs; (2) on cuda2, re-run the
# 2.1 G-edge graph (first runs were disturbed), checking that no other process uses the GPUs.
module load cuda-12.6
set -o pipefail     # a run that exits nonzero is logged as a "# FAILED" line
H=$(hostname -s); W=~/p4/node/$H; R=$W/results; D=/scratch/rvt2018/p4data; cd $W
while ! grep -q "all done" $R/progress.log 2>/dev/null; do sleep 30; done
others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
{
echo "alone"; ./commtest triad 1 20
./commtest busy 1 100000 compute & N1=$!; sleep 3
echo "noise1"; ./commtest triad 1 20
./commtest busy 1 100000 compute & N2=$!; sleep 3
echo "noise2"; ./commtest triad 1 20
kill $N1 $N2; wait $N1 $N2 2>/dev/null
} > $R/sigma.txt 2>&1
if [ $H = cuda2 ]; then
  for rep in 1 2 3; do for m in plain chunk peer; do for g in rmat26 rmat27; do
    while [ "$(others)" -gt 0 ]; do sleep 10; done
    ./pagerank run $D/$g.bin --gpus 2 --iters 30 --method $m 2>&1 | grep -E "^CSV|error" >> $R/size_rerun.txt \
      || echo "# FAILED (exit ${PIPESTATUS[0]}): pagerank run $g --gpus 2 --method $m" >> $R/size_rerun.txt
  done; done; done
  for rep in 1 2 3; do while [ "$(others)" -gt 0 ]; do sleep 10; done
    ./pagerank run $D/rmat26.bin --gpus 1 --iters 30 2>&1 | grep -E "^CSV|error" >> $R/size_rerun.txt \
      || echo "# FAILED (exit ${PIPESTATUS[0]}): pagerank run rmat26 --gpus 1" >> $R/size_rerun.txt; done
fi
echo "post done $(date +%T)" >> $R/progress.log
