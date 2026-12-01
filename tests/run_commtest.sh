#!/bin/bash
# Runs the four commtest measurements on the current host.
# History (2026-11-20 runs): it builds into the shared ~/p4/tests folder, so running it on several hosts
# at once mixed up their binaries (D-010: build per host, as home is shared); scripts/node_all.sh builds per host instead.
module load cuda-12.6
cd ~/p4/tests
nvcc -O3 -std=c++17 -arch=native -o commtest commtest.cu 2>&1 | grep -v -i deprecat
echo "##### $(hostname)  $(date)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo; echo "1) Setup cost, 3 fresh processes:"
for i in 1 2 3; do ./commtest setup; done
./commtest pipe
echo; echo "4) Straggler: triad (memory-bound) on GPU1 with other jobs on the same GPU"
echo "  alone:";                          ./commtest triad 1 20
./commtest busy 1 30 compute & B1=$!; sleep 3
echo "  + 1 compute-heavy job on GPU1:";  ./commtest triad 1 20
./commtest busy 1 30 compute & B2=$!; sleep 3
echo "  + 2 compute-heavy jobs on GPU1:"; ./commtest triad 1 20
echo "  GPU0 meanwhile (should be unaffected):"; ./commtest triad 0 20
kill $B1 $B2 2>/dev/null; wait $B1 $B2 2>/dev/null
./commtest busy 1 30 memory & B3=$!; sleep 3
echo "  + 1 memory-heavy job on GPU1:";   ./commtest triad 1 20
kill $B3 2>/dev/null; wait $B3 2>/dev/null
echo "  alone again:";                    ./commtest triad 1 20
