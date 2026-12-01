#!/bin/bash
# Builds the Brightspace submission: rvt2018_project4.zip = report + all source + readme.txt + results.
# Everything a readme.txt command needs must be in this list (the report generator too, so make_report.py runs).
cd "$(dirname "$0")/.."
set -e                       # a missing file stops the build of the zip
OUT=rvt2018_project4; rm -rf /tmp/$OUT /tmp/$OUT.zip; mkdir -p /tmp/$OUT
cp readme.txt report/report.pdf /tmp/$OUT/
mkdir -p /tmp/$OUT/{pagerank,suite,tests,scripts,analysis,results,multinode,report}
cp pagerank/pagerank.cu pagerank/pagerank_cpu.cpp /tmp/$OUT/pagerank/
cp suite/suite.cu /tmp/$OUT/suite/
cp tests/linktest.cu tests/commtest.cu tests/devprobe.cu tests/swapprobe.cu tests/graphstats.cpp /tmp/$OUT/tests/
cp multinode/mn.cu multinode/mnrun.sh multinode/mn_all.sh multinode/mn_extra.sh multinode/nsys_cuda4.sh multinode/plans.txt \
   multinode/mn_train.sh multinode/gpuidle.sh multinode/mn_nbody.sh multinode/gpuusers.sh /tmp/$OUT/multinode/
cp scripts/quick_start.sh scripts/node_all.sh scripts/clean_rerun.sh scripts/post_node.sh scripts/score_machine.sh /tmp/$OUT/scripts/
cp analysis/*.py /tmp/$OUT/analysis/
cp report/*.py report/*.json /tmp/$OUT/report/ && cp -r report/fig /tmp/$OUT/report/
cp -r results/cuda2 results/cuda3 results/cuda4 results/cuda5 results/multinode results/nsys results/machines results/gstats.txt \
   results/README.txt /tmp/$OUT/results/
(cd /tmp && zip -qr $OUT.zip $OUT)
mv /tmp/$OUT.zip . && ls -la $OUT.zip && unzip -l $OUT.zip | tail -1
