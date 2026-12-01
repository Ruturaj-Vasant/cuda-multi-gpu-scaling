#!/bin/bash
# Copies all experiment outputs from the CIMS machines into results/<host>/ of this repository, with uniform names.
# Run from the Mac (needs the ssh ControlMaster sessions to be open).
cd "$(dirname "$0")/.."
get() { scp -q -o BatchMode=yes "rvt2018@$1:$2" "results/$1/$3" 2>/dev/null && echo "  $1: $3"; }
for h in cuda2 cuda3; do
  mkdir -p results/$h
  for f in size size_rerun ef ef_clean strag strag_clean suite suite_clean probe probe2 swap link cpu sigma data.log progress.log; do
    n=$f; [[ $f == *.log ]] || n=$f.txt
    get $h "p4/node/$h/results/$n" $n
  done
done
h=cuda4; mkdir -p results/$h
get $h p4/pagerank/size_cuda4.txt size.txt
get $h p4/pagerank/ef_cuda4.txt ef.txt
get $h p4/pagerank/strag2_cuda4.txt strag.txt
get $h p4/pagerank/strag_cuda4.txt strag_nonoise.txt
get $h p4/pagerank/friendster_cuda4.txt friendster.txt
get $h p4/suite/suite_cuda4.txt suite.txt
get $h p4/tests/probe_cuda4.txt probe.txt
get $h p4/tests/swap_cuda4.txt swap.txt
get $h p4/pagerank/friendster_convert.log friendster_convert.log
get $h p4/node/cuda4/sigma_cuda4.txt sigma.txt
get $h p4/node/cuda4/results/probe2.txt probe2.txt
get cuda4 p4/node/cuda4/gstats.txt ../gstats.txt
