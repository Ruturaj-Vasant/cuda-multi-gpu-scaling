#!/bin/bash
# mn_nbody.sh: the n-body blind test of the multi-machine model (D-021: predictions from 1-GPU runs, committed before
# any timed multi-GPU run). Run on cuda4 after "ssh -A", like mn_all.sh.
#   bash mn_nbody.sh build   build mn in ~/p4/nbody/node/<host>/ on every machine (the shared ~/p4/node/ build is untouched)
#   bash mn_nbody.sh K       --check on 12000 bodies (not a timed size) on 1, 2, 4 and 7 GPUs
#   bash mn_nbody.sh B       1-GPU calibration: every size on one GPU of each type, 3 repeats
#   bash mn_nbody.sh C       timed multi-GPU runs, equal and speed-weighted split, 3 repeats.
#                            Only after the predictions (results/multinode/nbody_pred.csv) are committed.
# Before each run every machine of the configuration is checked with gpuusers.sh: the run waits (up to 30 min,
# checking every 20 s) while any machine is "busy"; other users' processes under 5% SM utilisation are logged, not waited for.
# Output: ~/p4/mn_results/nbody.txt, lines  RUN,<phase>,<config>,<split>,<rep>,<other GPU users>,MN,...
cd ~/p4/nbody; R=~/p4/mn_results; mkdir -p $R; OUT=$R/nbody.txt
export MN_DIR=~/p4/nbody/node
log() { echo "[$(date +%T)] nbody $*" >> $R/progress.log; }
HOSTS="cuda2 cuda3 cuda4 cuda5"
SIZES=(8192 16384 32768 65536 131072 262144)
declare -A IT=([8192]=400 [16384]=200 [32768]=100 [65536]=40 [131072]=10 [262144]=5 [12000]=10)
TIMED=(16384 32768 65536 131072 262144)
SINGLE=("cuda3:0" "cuda2:0" "cuda5:0" "cuda4:0")
MULTI=("cuda3:0,1" "cuda3:0 cuda5:0" "cuda3:0,1 cuda5:0" "cuda3:0,1 cuda2:0,1" "cuda3:0 cuda2:0 cuda5:0 cuda4:0"
       "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1")
# other GPU users on the machines of a config (gpuusers.sh on each machine, in parallel): "none" or "host=state..."
users() {
  local d=$(mktemp -d) out="" h
  for h in $(echo "$1" | tr ' ' '\n' | cut -d: -f1 | sort -u); do
    ssh -o BatchMode=yes $h.cims.nyu.edu "bash ~/p4/nbody/gpuusers.sh" > $d/$h 2>/dev/null &
  done; wait
  for h in $(ls $d); do
    r=$(cat $d/$h); [ -z "$r" ] && r=busy:unreachable
    [ "$r" != none ] && out+="$h=$r"
  done
  rm -rf $d; echo "${out:-none}"
}
# speed weights (D-014): 1000 / median 1-GPU time of this size on the GPU type of each GPU in the config
weights() {
  local cfg=$1 n=$2 ws="" h g t
  for nd in $cfg; do h=${nd%%:*}; for g in $(echo ${nd#*:} | tr , ' '); do
    t=$(grep "^RUN,B,$h:0,even,.*,MN,nbody,$n," $OUT | grep -v 'busy:' | cut -d, -f15 | sort -g | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
    [ -z "$t" ] && { echo "no calibration for $h $n" >&2; exit 1; }
    ws+="${ws:+,}$(echo "1000/$t" | bc -l | cut -c1-8)"; done; done; echo $ws; }
# run <phase> <config> <split> <repeat> <bodies> [extra mn args]: waits while a machine is busy, appends one RUN line
run() {
  local phase=$1 cfg=$2 split=$3 rep=$4 n=$5; shift 5
  local w=$split; [ "$split" = speed ] && w=$(weights "$cfg" $n)
  [ -z "$w" ] && { echo "RUN,$phase,$cfg,$split,$rep,none,NOWEIGHTS" >> $OUT; return; }   # never fall back to an even split
  local t0=$(date +%s) bz=$(users "$cfg")
  while [[ $bz == *busy:* ]] && [ $(( $(date +%s) - t0 )) -lt 1800 ]; do sleep 20; bz=$(users "$cfg"); done
  local line=$(timeout 900 bash mnrun.sh "$cfg" "$w" nbody $n --iters ${IT[$n]} "$@" 2>>$R/nbody_err.log)
  echo "RUN,$phase,$cfg,$split,$rep,$bz,${line:-FAILED}" >> $OUT; }

case $1 in
build)
  for h in $HOSTS; do ssh -o BatchMode=yes $h.cims.nyu.edu "source /etc/profile.d/modules.sh; module load cuda-12.6; mkdir -p ~/p4/nbody/node/$h && cd ~/p4/nbody/node/$h && nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o mn ~/p4/nbody/mn.cu -lcublas -Xlinker -rpath,/usr/local/stow/cuda-12.6/lib64" & done; wait ;;
K)
  log "K check"
  run K "cuda2:0" even 1 12000 --check; run K "cuda3:0,1" even 1 12000 --check
  run K "cuda3:0 cuda2:0 cuda5:0 cuda4:0" 3,2,1,1 1 12000 --check; run K "${MULTI[5]}" even 1 12000 --check ;;
B)
  log "B single GPUs"
  for rep in 1 2 3; do for n in "${SIZES[@]}"; do for cfg in "${SINGLE[@]}"; do run B "$cfg" even $rep $n; done; done; done
  log "B done" ;;
C)
  log "C multi"
  for rep in 1 2 3; do for n in "${TIMED[@]}"; do for cfg in "${MULTI[@]}"; do for sp in even speed; do run C "$cfg" $sp $rep $n; done; done; done
    log "C rep $rep done"; done
  log "C done" ;;
*) echo "usage: bash mn_nbody.sh build|K|B|C" >&2; exit 1 ;;
esac
