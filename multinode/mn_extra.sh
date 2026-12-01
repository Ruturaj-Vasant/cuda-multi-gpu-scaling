#!/bin/bash
# mn_extra.sh: two follow-up experiments after mn_all.sh (same machines, same checks before every run).
#   D) PageRank with the model-guided split (multinode/plans.txt, from analysis/mn_analyze.py plan), interleaved with
#      the equal and speed-weighted splits, 3 repeats.
#   E) emulated slower links (mn --bw <Mbit/s>) for heat, Monte Carlo and PageRank, 2 and 4 machines, 3 repeats.
# Run on cuda4 after "ssh -A", like mn_all.sh; the helpers busy, run and weights are those of mn_all.sh, except that the
# speed weights come from the clean phase-B runs (mn_clean.txt) and the split "model" uses the weights from plans.txt.
# Usage: bash mn_extra.sh [output name, default mn_extra.txt]. Every run starts only after a check that no other user
# has a GPU process on its machines (waits up to 30 min, then runs and records who was there).
# Output: ~/p4/mn_results/<name>, lines  RUN,<phase>,<config>,<split>,<rep>,<busy hosts>,MN,...
cd ~/p4/multinode; R=~/p4/mn_results; mkdir -p $R; OUT=$R/${1:-mn_extra.txt}; CLEAN=$R/mn_clean.txt; M=/scratch/rvt2018/mn
log() { echo "[$(date +%T)] $*" >> $R/progress.log; }
HOSTS="cuda2 cuda3 cuda4 cuda5"
log "build"
for h in $HOSTS; do ssh -o BatchMode=yes $h.cims.nyu.edu "source /etc/profile.d/modules.sh; module load cuda-12.6; cd ~/p4/node/$h && nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o mn.new ~/p4/multinode/mn.cu -lcublas -Xlinker -rpath,/usr/local/stow/cuda-12.6/lib64 && mv -f mn.new mn" & done; wait
# hosts in this config that have a GPU process of someone else when the run starts
busy() {
  local b=""
  for h in $(echo "$1" | tr ' ' '\n' | cut -d: -f1 | sort -u); do
    n=$(ssh -o BatchMode=yes $h.cims.nyu.edu "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l")
    [ "$n" -gt 0 ] && b+="$h;"
  done
  echo "${b:-none}"
}
# run <phase> <config> <split: even|speed|model|w,w,...> <repeat> <mn args...>: waits for idle GPUs, appends one RUN line
run() {
  local phase=$1 cfg=$2 split=$3 rep=$4; shift 4
  local w=$split; [ "$split" = speed ] && w=$(weights "$cfg" "$*"); [ "$split" = model ] && w=$W
  local t0=$(date +%s) bz=$(busy "$cfg")
  while [ "$bz" != none ] && [ $(( $(date +%s) - t0 )) -lt 1800 ]; do sleep 20; bz=$(busy "$cfg"); done
  local line=$(timeout 900 bash mnrun.sh "$cfg" $w "$@" 2>>$R/err.log)
  echo "RUN,$phase,$cfg,$split,$rep,$bz,${line:-FAILED}" >> $OUT; }
# speed weights: 1000 / (median 1-GPU time of this workload on the GPU type of each GPU in the config)
weights() {
  local cfg=$1 wl=$2 ws=""
  for nd in $cfg; do h=${nd%%:*}; for g in $(echo ${nd#*:} | tr , ' '); do
    t=$(grep "^RUN,B,$h:0,even,.*$(echo "$wl" | cut -d' ' -f1-2 | sed 's#.*/##; s/ /,/')" $CLEAN | grep -v FAILED | cut -d, -f15 | sort -g | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
    ws+="${ws:+,}$(echo "1000/$t" | bc -l | cut -c1-8)"; done; done; echo $ws; }

log "redo the clean run's one failed run (hung on a port collision, fixed by the handshake)"
OUT0=$OUT; OUT=$CLEAN; run C "cuda3:0,1 cuda2:0,1" even 1 heat 4096 --iters 200; OUT=$OUT0
log "D model-guided split"
for rep in 1 2 3; do
  while IFS='|' read -r -u 3 tag g cfg w rest; do
    run D "$cfg" even $rep pr $M/$g --iters 20
    run D "$cfg" speed $rep pr $M/$g --iters 20
    W="$w"; run D "$cfg" model $rep pr $M/$g --iters 20
  done 3< ~/p4/multinode/plans.txt
done
log "E slower links"
for rep in 1 2 3; do for bw in 0 50 100 200 400; do
  for cfg in "cuda3:0,1 cuda2:0,1" "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1"; do
    for wl in "heat 16384 --iters 100" "mc 512 --iters 5" "pr $M/rmat20_ef256.bin --iters 20" "pr $M/rmat20_ef64.bin --iters 20"; do
      b=""; [ $bw -gt 0 ] && b="--bw $bw"
      run E$bw "$cfg" speed $rep $wl $b
    done; done; done; log "E rep $rep done"; done
log "extra done"
