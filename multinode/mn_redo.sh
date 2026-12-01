#!/bin/bash
# mn_redo.sh: repeat every run that uses cuda5, each started only when no other user has a GPU process on any machine
# of that run (another user's jobs ran on cuda5 during mn_all.sh). Same output format, file mn_redo.txt.
#   bash mn_redo.sh "<machines allowed>" [skipB]   e.g. "cuda3 cuda5" while other machines are lent to another user
# Run on cuda4 after "ssh -A", like mn_all.sh; same workloads, configurations and helpers, except that a run starts
# only after 3 clean checks in a row, and the speed weights prefer phase-B runs that had no other user on the GPUs.
# Output: ~/p4/mn_results/mn_redo.txt, lines  RUN,<phase>,<config>,<split>,<rep>,<busy hosts>,MN,...
ALLOW=${1:-cuda2 cuda3 cuda4 cuda5}; SKIPB=$2
cd ~/p4/multinode; R=~/p4/mn_results; mkdir -p $R; OUT=$R/mn_redo.txt; ALL=$R/mn.txt; M=/scratch/rvt2018/mn
log() { echo "[$(date +%T)] $*" >> $R/progress.log; }
HOSTS="$ALLOW"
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
  local t0=$(date +%s) ok=0
  while [ $ok -lt 3 ] && [ $(( $(date +%s) - t0 )) -lt 1800 ]; do   # 3 clean checks in a row, at most 30 min
    if [ "$(busy "$cfg")" = none ]; then ok=$((ok + 1)); else ok=0; sleep 20; fi; done
  local bz=$(busy "$cfg")
  local line=$(timeout 900 bash mnrun.sh "$cfg" $w "$@" 2>>$R/err.log)
  echo "RUN,$phase,$cfg,$split,$rep,$bz,${line:-FAILED}" >> $OUT; }
# speed weights: 1000 / (median 1-GPU time of this workload on the GPU type of each GPU in the config)
weights() {
  local cfg=$1 wl=$2 ws=""
  for nd in $cfg; do h=${nd%%:*}; for g in $(echo ${nd#*:} | tr , ' '); do
    k="^RUN,B,$h:0,even,.*$(echo "$wl" | cut -d' ' -f1-2 | sed 's#.*/##; s/ /,/')"
    t=$(cat $OUT $ALL | grep "$k" | grep -v FAILED | grep -v -E ",cuda[0-9];" | cut -d, -f15 | sort -g | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
    [ -z "$t" ] && t=$(cat $OUT $ALL | grep "$k" | grep -v FAILED | cut -d, -f15 | sort -g | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')   # no clean run: use all
    ws+="${ws:+,}$(echo "1000/$t" | bc -l | cut -c1-8)"; done; done; echo $ws; }

WL=("mc 512 --iters 5" "heat 16384 --iters 100" "heat 4096 --iters 200" "pr $M/lj.bin --iters 20"
    "pr $M/rmat22.bin --iters 20" "pr $M/rmat20_ef64.bin --iters 20" "pr $M/rmat20_ef256.bin --iters 20")
SINGLE=("cuda3:0" "cuda2:0" "cuda5:0" "cuda4:0")
MULTI=("cuda3:0,1" "cuda3:0 cuda5:0" "cuda3:0,1 cuda5:0" "cuda3:0,1 cuda2:0,1" "cuda3:0 cuda2:0 cuda5:0 cuda4:0"
       "cuda3:0,1 cuda2:0,1 cuda5:0" "cuda3:0,1 cuda2:0,1 cuda4:0,1" "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1")

log "redo B cuda5"
[ -z "$SKIPB" ] && for rep in 1 2 3; do for wl in "${WL[@]}"; do run B "cuda5:0" even $rep $wl; done; done
log "redo C with cuda5, machines: $ALLOW"
for rep in 1 2 3; do for wl in "${WL[@]}"; do for cfg in "${MULTI[@]}"; do [[ $cfg == *cuda5* ]] || continue
  okh=1; for h in $(echo "$cfg" | tr ' ' '\n' | cut -d: -f1); do [[ " $ALLOW " == *" $h "* ]] || okh=0; done; [ $okh = 1 ] || continue
  for sp in even speed; do run C "$cfg" $sp $rep $wl; done; done; done; log "redo C rep $rep done"; done
log "redo done"
