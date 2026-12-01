#!/bin/bash
# mn_all.sh: the complete multi-machine experiment (run on cuda4 after "ssh -A", so machines can log into each other).
#   A) network probe: ring all-gather time vs message size on 2, 3, 4 machines
#   B) every workload on one GPU of each type (gives each GPU type's speed for that workload)
#   C) every workload on 2..7 GPUs over 1..4 machines, equal split and speed-weighted split, 3 repeats
# Usage: bash mn_all.sh [output name, default mn.txt]. Every run starts only after a check that no other user has a
# GPU process on its machines (waits up to 30 min, then runs and records who was there).
# Output: ~/p4/mn_results/<name>, lines  RUN,<phase>,<config>,<split>,<rep>,<busy hosts>,MN,...
cd ~/p4/multinode; R=~/p4/mn_results; mkdir -p $R; OUT=$R/${1:-mn.txt}; M=/scratch/rvt2018/mn
log() { echo "[$(date +%T)] $*" >> $R/progress.log; }
HOSTS="cuda2 cuda3 cuda4 cuda5"
log "build"
for h in $HOSTS; do ssh -o BatchMode=yes $h.cims.nyu.edu "source /etc/profile.d/modules.sh; module load cuda-12.6; cd ~/p4/node/$h && nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o mn ~/p4/multinode/mn.cu -lcublas -Xlinker -rpath,/usr/local/stow/cuda-12.6/lib64" & done; wait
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
  local w=$split; [ "$split" = speed ] && w=$(weights "$cfg" "$*")
  local t0=$(date +%s) bz=$(busy "$cfg")
  while [ "$bz" != none ] && [ $(( $(date +%s) - t0 )) -lt 1800 ]; do sleep 20; bz=$(busy "$cfg"); done
  local line=$(timeout 900 bash mnrun.sh "$cfg" $w "$@" 2>>$R/err.log)
  echo "RUN,$phase,$cfg,$split,$rep,$bz,${line:-FAILED}" >> $OUT; }
# speed weights: 1000 / (median 1-GPU time of this workload on the GPU type of each GPU in the config)
weights() {
  local cfg=$1 wl=$2 ws=""
  for nd in $cfg; do h=${nd%%:*}; for g in $(echo ${nd#*:} | tr , ' '); do
    t=$(grep "^RUN,B,$h:0,even,.*$(echo "$wl" | cut -d' ' -f1-2 | sed 's#.*/##; s/ /,/')" $OUT | grep -v FAILED | cut -d, -f15 | sort -g | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
    ws+="${ws:+,}$(echo "1000/$t" | bc -l | cut -c1-8)"; done; done; echo $ws; }

WL=("mc 512 --iters 5" "heat 16384 --iters 100" "heat 4096 --iters 200" "pr $M/lj.bin --iters 20"
    "pr $M/rmat22.bin --iters 20" "pr $M/rmat20_ef64.bin --iters 20" "pr $M/rmat20_ef256.bin --iters 20")
SINGLE=("cuda3:0" "cuda2:0" "cuda5:0" "cuda4:0")
MULTI=("cuda3:0,1" "cuda3:0 cuda5:0" "cuda3:0,1 cuda5:0" "cuda3:0,1 cuda2:0,1" "cuda3:0 cuda2:0 cuda5:0 cuda4:0"
       "cuda3:0,1 cuda2:0,1 cuda5:0" "cuda3:0,1 cuda2:0,1 cuda4:0,1" "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1")

log "A network probe"
for cfg in "cuda3:0 cuda5:0" "cuda3:0 cuda5:0 cuda2:0" "cuda3:0 cuda5:0 cuda2:0 cuda4:0"; do
  for b in 4096 65536 1048576 4194304 16777216; do run A "$cfg" even 1 net $b --iters 20; done; done
log "B single GPUs"
for rep in 1 2 3; do for wl in "${WL[@]}"; do for cfg in "${SINGLE[@]}"; do run B "$cfg" even $rep $wl; done; done; done
log "C multi"
for rep in 1 2 3; do for wl in "${WL[@]}"; do for cfg in "${MULTI[@]}"; do for sp in even speed; do run C "$cfg" $sp $rep $wl; done; done; done
  log "C rep $rep done"; done
log "all done"
