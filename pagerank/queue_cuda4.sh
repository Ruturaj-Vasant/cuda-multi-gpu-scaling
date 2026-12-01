#!/bin/bash
# One queue so that only one GPU experiment runs at a time on cuda4:
# wait for the size sweep -> straggler tests -> edge-factor sweep -> Friendster.
module load cuda-12.6
cd ~/p4/pagerank
while pgrep -f sweep_size.sh > /dev/null; do sleep 15; done
echo "start straggler $(date)"
bash straggler.sh /scratch/rvt2018/p4data/lj.bin ~/p4/pagerank/strag_cuda4.txt peer
bash straggler.sh /scratch/rvt2018/p4data/rmat25.bin ~/p4/pagerank/strag_cuda4.txt peer
echo "start ef sweep $(date)"
bash sweep_ef.sh /scratch/rvt2018/p4data ~/p4/pagerank/ef_cuda4.txt
echo "start friendster $(date)"
OUT=~/p4/pagerank/friendster_cuda4.txt; G=/scratch/rvt2018/p4data/friendster.bin
echo "# friendster $(hostname) $(date)" >> $OUT
./pagerank run $G --gpus 1 --iters 20 >> $OUT 2>&1
for rep in 1 2; do for m in plain chunk peer p2p; do
  ./pagerank run $G --gpus 2 --iters 20 --method $m 2>&1 | grep -E "^CSV|^setup|GPU[01]:|error" >> $OUT
done; done
echo "# done $(date)" >> $OUT
echo "all done $(date)"
