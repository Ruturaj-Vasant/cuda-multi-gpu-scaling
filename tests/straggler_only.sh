#!/bin/bash
# Reruns only part 4 of run_commtest.sh, the straggler test (D-008: stragglers made on purpose with noise jobs on GPU1): triad on GPU1 alone, then with
# 1 and 2 compute-heavy noise jobs and 1 memory-heavy noise job on the same GPU.
module load cuda-12.6; cd ~/p4/tests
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
