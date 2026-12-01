#!/bin/bash
# Clean re-run of the experiment groups that other users' GPU jobs disturbed.
# Every run starts only when no other process uses a GPU (for 5 s), and is marked DIRTY if one
# appears while it runs. Usage: bash clean_rerun.sh "<groups: ef strag suite>"
module load cuda-12.6
H=$(hostname -s); W=~/p4/node/$H; R=$W/results; D=/scratch/rvt2018/p4data; cd $W
while pgrep -f post_node.sh > /dev/null; do sleep 15; done       # let the earlier rerun finish first
mine() { pgrep -d, -u rvt2018 -f "commtest busy" ; }
others() {   # GPU processes that are neither my noise jobs nor the benchmark itself
  # The benchmark runs from $W; before Nov 22 this check counted it too, so almost every run was marked DIRTY
  # (results/cuda2/*_clean_raw.txt). Those runs were judged by their repeats instead (analysis/audit.py).
  local m=",$(mine),"; local c=0
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do
    [[ $m == *",$p,"* ]] && continue
    [ "$(readlink /proc/$p/cwd 2>/dev/null)" = "$W" ] && continue
    c=$((c+1))
  done
  echo $c
}
# wait until no other process has used a GPU for 5 one-second checks in a row
wait_free() {
  local ok=0
  while [ $ok -lt 5 ]; do
    if [ "$(others)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi
    sleep 1
  done
}
# run "<outfile>" "<line filter>" cmd...  -> appends output lines; prefixes DIRTY if another job showed up;
# a command that exits nonzero (failed check, CUDA error, no matching line) adds a "# FAILED" line
run() {
  local out=$1 filt=$2; shift 2; wait_free
  local tmp=$(mktemp); ( set -o pipefail; "$@" 2>&1 | grep -E "$filt" > $tmp ) &
  local pid=$!; local dirty=0
  while kill -0 $pid 2>/dev/null; do [ "$(others)" -gt 0 ] && dirty=1; sleep 0.5; done
  wait $pid; local status=$?
  if [ $dirty -eq 1 ]; then sed 's/^/DIRTY,/' $tmp >> $out; else cat $tmp >> $out; fi
  [ $status -ne 0 ] && echo "# FAILED (exit $status): $*" >> $out
  rm -f $tmp
}
for grp in $1; do
  echo "[$(date +%T)] clean $grp" >> $R/progress.log
  case $grp in
  ef)
    for g in rmat22_ef2 rmat22_ef4 rmat22_ef8 rmat22 rmat22_ef32 roadNet-CA soc-LiveJournal1; do for rep in 1 2 3; do
      run $R/ef_clean.txt "^CSV|error" ./pagerank run $D/$g.bin --gpus 1 --iters 30
      for m in plain chunk peer p2p; do run $R/ef_clean.txt "^CSV|error" ./pagerank run $D/$g.bin --gpus 2 --iters 30 --method $m; done
    done; done ;;
  strag)
    for g in soc-LiveJournal1 rmat25; do
      for lab in noise0 noise1 noise2; do
        wait_free
        [ $lab = noise1 ] && { ./commtest busy 1 100000 compute & N1=$!; sleep 3; }
        [ $lab = noise2 ] && { ./commtest busy 1 100000 compute & N2=$!; sleep 3; }
        for rep in 1 2; do
          run $R/strag_clean.txt "^CSV" bash -c "./pagerank run $D/$g.bin --gpus 1 --iters 30 | sed 's/^CSV/CSV,$lab/'"
          for f in 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.9; do
            run $R/strag_clean.txt "^CSV" bash -c "./pagerank run $D/$g.bin --gpus 2 --iters 30 --method peer --split $f | sed 's/^CSV/CSV,$lab/'"
          done
        done
      done
      kill $N1 $N2 2>/dev/null; wait $N1 $N2 2>/dev/null
    done ;;
  suite)
    for rep in 1 2 3; do
      for s in 1 4 16 64 256; do for g in 1 2; do run $R/suite_clean.txt "^SUITE" ./suite mc $s --gpus $g --iters 5; done; done
      for s in 0.1 1 2 4 10; do for g in 1 2; do run $R/suite_clean.txt "^SUITE" ./suite sieve $s --gpus $g --iters 2; done; done
      for s in 1024 2048 4096 8192 16384 32768; do
        run $R/suite_clean.txt "^SUITE" ./suite heat $s --gpus 1 --iters 100
        for m in plain chunk peer p2p; do run $R/suite_clean.txt "^SUITE" ./suite heat $s --gpus 2 --iters 100 --method $m; done
      done
      for s in 16 64 256 1024; do for m in plain chunk; do for g in 1 2; do run $R/suite_clean.txt "^SUITE" ./suite stream $s --gpus $g --iters 5 --method $m; done; done; done
    done ;;
  esac
done
echo "[$(date +%T)] clean done" >> $R/progress.log
