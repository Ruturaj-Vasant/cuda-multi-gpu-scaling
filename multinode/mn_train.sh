#!/bin/bash
# mn_train.sh: the data-parallel training experiment (D-020: synchronous SGD, predicted blind before
# the timed multi-GPU runs). Run on cuda4 after "ssh -A".
#   bash mn_train.sh build   build mn in ~/p4/train/node/<host>/ on every machine (own folder: other work uses ~/p4/node)
#   bash mn_train.sh check   --check runs (H = 64 and 300, not in the timed set) on 1, 2, 3, 4 machines, uneven splits
#   bash mn_train.sh B       phase B: every workload on GPU0 of each machine, 3 repeats (the model's calibration)
#   bash mn_train.sh C       phase C: every workload on the 8 configurations of mn_all.sh, even and speed split, 3 repeats
# Workloads: size sweep (H = 96 .. 61440 at global batch 8192) and batch sweep (H = 480, 2400 at batch 32K .. 512K).
# Phase C must start only after the predictions (results/multinode/train_pred.csv) are committed.
# Every run first waits until gpuidle.sh says each machine of the configuration is free (up to 30 min), and records it.
# Output: ~/p4/mn_results/train.txt, lines  RUN,<phase>,<config>,<split>,<rep>,<idle state>,MN,...
# Rerunning a phase resumes it: runs already recorded (not FAILED) are skipped; a run cut off mid-way left no line.
cd ~/p4/train; R=~/p4/mn_results; mkdir -p $R; OUT=$R/train.txt; export MN_DIR=~/p4/train/node
log() { echo "[$(date +%T)] train $*" >> $R/progress.log; }
HOSTS="cuda2 cuda3 cuda4 cuda5"
# idle state of the machines of a config (gpuidle.sh on each): "none", "low:..." or "BUSY:..." (any machine busy)
idle() {
  local b="" s
  for h in $(echo "$1" | tr ' ' '\n' | cut -d: -f1 | sort -u); do
    s=$(ssh -o BatchMode=yes $h.cims.nyu.edu "bash ~/p4/train/gpuidle.sh"); [ -z "$s" ] && s="BUSY:$h/unreachable"
    [ "$s" != none ] && b+="${b:+;}$s"
  done
  case "$b" in *BUSY*) echo "BUSY:${b//BUSY:/}";; "") echo none;; *) echo "low:${b//low:/}";; esac
}
# run <phase> <config> <split> <repeat> train <H> --batch <B> ...: waits until idle, appends one RUN line
run() {
  local phase=$1 cfg=$2 split=$3 rep=$4; shift 4
  # resume: skip a run whose line (same phase, config, split, repeat, workload) is already in the output and not FAILED
  grep -F "RUN,$phase,$cfg,$split,$rep," $OUT 2>/dev/null | grep -q ",MN,train,$2x$4," && return
  local w=$split; [ "$split" = speed ] && w=$(weights "$cfg" "$2" "$4")   # args: train <H> --batch <B> ...
  [ -z "$w" ] && { echo "RUN,$phase,$cfg,$split,$rep,none,NOWEIGHTS" >> $OUT; return; }   # never fall back to an even split
  local t0=$(date +%s) bz=$(idle "$cfg")
  while [[ "$bz" == BUSY* ]] && [ $(( $(date +%s) - t0 )) -lt 1800 ]; do sleep 20; bz=$(idle "$cfg"); done
  local line=$(timeout 1200 bash mnrun.sh "$cfg" "$w" "$@" 2>>$R/train_err.log)
  echo "RUN,$phase,$cfg,$split,$rep,${bz// /_},${line:-FAILED}" >> $OUT; }
# D-014 speed weights: 1000 / median phase-B time of this workload on the GPU type of each GPU in the config
weights() {
  local cfg=$1 H=$2 B=$3 ws=""
  for nd in $cfg; do h=${nd%%:*}; for g in $(echo ${nd#*:} | tr , ' '); do
    t=$(grep "^RUN,B,$h:0,even,.*,MN,train,${H}x$B," $OUT | grep -v ',BUSY' | cut -d, -f15 | sort -g | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
    [ -z "$t" ] && { echo "no clean phase-B time for $h ${H}x$B" >&2; echo ""; return; }   # same rule as mn_train.py t1_table
    ws+="${ws:+,}$(echo "1000/$t" | bc -l | cut -c1-8)"; done; done; echo $ws; }

WL=("96 --batch 8192 --iters 50" "480 --batch 8192 --iters 50" "2400 --batch 8192 --iters 20" "12288 --batch 8192 --iters 10"
    "61440 --batch 8192 --iters 5" "480 --batch 32768 --iters 20" "480 --batch 131072 --iters 10" "480 --batch 524288 --iters 5"
    "2400 --batch 32768 --iters 10" "2400 --batch 131072 --iters 5" "2400 --batch 524288 --iters 5")
SINGLE=("cuda3:0" "cuda2:0" "cuda5:0" "cuda4:0")
MULTI=("cuda3:0,1" "cuda3:0 cuda5:0" "cuda3:0,1 cuda5:0" "cuda3:0,1 cuda2:0,1" "cuda3:0 cuda2:0 cuda5:0 cuda4:0"
       "cuda3:0,1 cuda2:0,1 cuda5:0" "cuda3:0,1 cuda2:0,1 cuda4:0,1" "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1")
case $1 in
build) for h in $HOSTS; do ssh -o BatchMode=yes $h.cims.nyu.edu "source /etc/profile.d/modules.sh; module load cuda-12.6; mkdir -p ~/p4/train/node/$h; cd ~/p4/train/node/$h && nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o mn ~/p4/train/mn.cu -lcublas -Xlinker -rpath,/usr/local/stow/cuda-12.6/lib64" & done; wait;;
check) log check
  for c in "cuda3:0|even|64 --batch 1000 --chunk 300" "cuda3:0,1|3,1|64 --batch 1000 --chunk 300" "cuda3:0 cuda5:0|3,1|64 --batch 1000 --chunk 300" \
           "cuda4:0 cuda2:0 cuda3:0|even|300 --batch 3001" "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1|1,2,3,1,2,1,1|64 --batch 1000 --chunk 100"; do
    IFS='|' read cfg w a <<< "$c"; run check "$cfg" $w 1 train $a --iters 20 --check; done;;
B) log "B single GPUs"
  for rep in 1 2 3; do for wl in "${WL[@]}"; do for cfg in "${SINGLE[@]}"; do run B "$cfg" even $rep train $wl; done; done; done; log "B done";;
C) log "C multi"
  for rep in 1 2 3; do for wl in "${WL[@]}"; do for cfg in "${MULTI[@]}"; do for sp in even speed; do run C "$cfg" $sp $rep train $wl; done; done; done
    log "C rep $rep done"; done; log "C done";;
*) echo "usage: bash mn_train.sh build|check|B|C"; exit 1;;
esac
