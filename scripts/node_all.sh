#!/bin/bash
# Runs the complete experiment set on ONE machine, in its own folder (home is shared by all
# cuda machines, so every machine builds its own binaries in ~/p4/node/<host>).
# Usage: bash node_all.sh <local-scratch-dir>      e.g. /scratch/rvt2018/p4data
module load cuda-12.6
set -o pipefail     # a run that exits nonzero (failed check, CUDA error) is logged as a "# FAILED" line
H=$(hostname -s); W=~/p4/node/$H; D=$1; SRC=~/p4/src; R=$W/results
mkdir -p $W $D $R; cd $W
log() { echo "[$(date +%T)] $*" >> $R/progress.log; }
gpu_state() { echo "# GPU state $(date +%T): $(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ';')" >> $1; }
log "build"
F="-O3 -std=c++17 -arch=native"
nvcc $F -Xcompiler -fopenmp -o pagerank $SRC/pagerank.cu 2>&1 | grep -v -i deprecat
for p in suite commtest devprobe swapprobe linktest; do nvcc $F -o $p $SRC/$p.cu 2>&1 | grep -v -i deprecat; done

log "probes"
./linktest > $R/link.txt 2>&1
./devprobe 0 > $R/probe.txt 2>&1; ./devprobe 1 >> $R/probe.txt 2>&1
./swapprobe > $R/swap.txt 2>&1

log "data"
export OMP_NUM_THREADS=48          # same thread count everywhere => identical R-MAT graphs
for s in 16 18 20 22 24 25 26 27; do [ -f $D/rmat$s.bin ] || ./pagerank gen $s 16 $D/rmat$s.bin >> $R/data.log 2>&1; done
for ef in 2 4 8 32; do [ -f $D/rmat22_ef$ef.bin ] || ./pagerank gen 22 $ef $D/rmat22_ef$ef.bin >> $R/data.log 2>&1; done
unset OMP_NUM_THREADS
for g in soc-LiveJournal1 roadNet-CA; do
  [ -f $D/$g.bin ] || { curl -sS -o $D/$g.txt.gz https://snap.stanford.edu/data/$g.txt.gz && ./pagerank convert $D/$g.txt.gz $D/$g.bin >> $R/data.log 2>&1; }
done
md5sum $D/rmat16.bin $D/rmat20.bin >> $R/data.log

pr_set() {   # $1 graph, $2 outfile
  for rep in 1 2 3; do
    ./pagerank run $1 --gpus 1 --iters 30 2>&1 | grep -E "^CSV|error" >> $2 || echo "# FAILED (exit ${PIPESTATUS[0]}): pagerank run $1 --gpus 1" >> $2
    for m in plain chunk peer p2p; do
      ./pagerank run $1 --gpus 2 --iters 30 --method $m 2>&1 | grep -E "^CSV|error|not supported" >> $2 || echo "# FAILED (exit ${PIPESTATUS[0]}): pagerank run $1 --gpus 2 --method $m" >> $2
    done
  done
}
log "size sweep"; gpu_state $R/size.txt
for s in 16 18 20 22 24 25 26 27; do pr_set $D/rmat$s.bin $R/size.txt; done
log "ef sweep"; gpu_state $R/ef.txt
for g in rmat22_ef2 rmat22_ef4 rmat22_ef8 rmat22 rmat22_ef32 roadNet-CA soc-LiveJournal1; do pr_set $D/$g.bin $R/ef.txt; done

log "straggler"
strag() {   # $1 graph
  for lab in noise0 noise1 noise2; do
    if [ $lab = noise1 ]; then ./commtest busy 1 100000 compute & N1=$!; sleep 3; fi
    if [ $lab = noise2 ]; then ./commtest busy 1 100000 compute & N2=$!; sleep 3; fi
    gpu_state $R/strag.txt
    for rep in 1 2; do
      ./pagerank run $1 --gpus 1 --iters 30 | grep ^CSV | sed "s/^CSV/CSV,$lab/" >> $R/strag.txt || echo "# FAILED (exit ${PIPESTATUS[0]}): pagerank run $1 --gpus 1 ($lab)" >> $R/strag.txt
      for f in 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.9; do
        ./pagerank run $1 --gpus 2 --iters 30 --method peer --split $f | grep ^CSV | sed "s/^CSV/CSV,$lab/" >> $R/strag.txt || echo "# FAILED (exit ${PIPESTATUS[0]}): pagerank run $1 --gpus 2 --split $f ($lab)" >> $R/strag.txt
      done
    done
  done
  kill $N1 $N2; wait $N1 $N2 2>/dev/null
}
strag $D/soc-LiveJournal1.bin; strag $D/rmat25.bin

log "suite"; gpu_state $R/suite.txt
run() { ./suite "$@" 2>/dev/null | grep ^SUITE >> $R/suite.txt || echo "# FAILED (exit ${PIPESTATUS[0]}): suite $*" >> $R/suite.txt; }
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

log "cpu baselines"
for g in rmat16 rmat18 rmat20 rmat22 rmat24 soc-LiveJournal1 roadNet-CA; do
  for t in 1 $(($(nproc)/2)) $(nproc); do
    [ $t -eq 1 ] && [ $g = rmat24 ] && continue
    echo "CPUBASE,$g,$t,$(./pagerank run $D/$g.bin --cpu-only --iters 10 --threads $t | grep '^CPU')" >> $R/cpu.txt
  done
done
log "all done"
