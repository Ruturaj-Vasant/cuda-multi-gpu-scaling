#!/bin/bash
# Edge-factor sweep at fixed vertex count (2^22): changes work per step vs. data swapped per step.
# Also real graphs (LiveJournal, roadNet-CA) and quiet-machine CPU baselines.
# Usage: bash sweep_ef.sh <datadir> <outfile>
module load cuda-12.6
D=$1; OUT=$2
cd ~/p4/pagerank
echo "# ef-sweep $(hostname) $(date)" >> $OUT
[ -f $D/roadNet-CA.bin ] || { curl -sS -o $D/roadNet-CA.txt.gz https://snap.stanford.edu/data/roadNet-CA.txt.gz && ./pagerank convert $D/roadNet-CA.txt.gz $D/roadNet-CA.bin >> $OUT.log 2>&1; }
for ef in 2 4 8 32; do [ -f $D/rmat22_ef$ef.bin ] || ./pagerank gen 22 $ef $D/rmat22_ef$ef.bin >> $OUT.log 2>&1; done
for G in $D/rmat22_ef2.bin $D/rmat22_ef4.bin $D/rmat22_ef8.bin $D/rmat22.bin $D/rmat22_ef32.bin $D/roadNet-CA.bin $D/lj.bin; do
  for rep in 1 2 3; do
    ./pagerank run $G --gpus 1 --iters 30 2>&1 | tee -a $OUT.log | grep -E "^CSV|error" >> $OUT
    for m in plain chunk peer p2p; do
      ./pagerank run $G --gpus 2 --iters 30 --method $m 2>&1 | tee -a $OUT.log | grep -E "^CSV|error" >> $OUT
    done
  done
done
# CPU baselines on a quiet machine: 1, 24 (physical cores) and 48 threads
for G in $D/rmat16.bin $D/rmat18.bin $D/rmat20.bin $D/rmat22.bin $D/rmat24.bin $D/lj.bin $D/roadNet-CA.bin; do
  for t in 1 24 48; do
    [ $t -eq 1 ] && [ "$(basename $G)" = "rmat24.bin" ] && continue
    echo "CPUBASE,$(basename $G),$t,$(./pagerank run $G --cpu-only --iters 10 --threads $t | grep '^CPU' )" >> $OUT
  done
done
echo "# done $(date)" >> $OUT
