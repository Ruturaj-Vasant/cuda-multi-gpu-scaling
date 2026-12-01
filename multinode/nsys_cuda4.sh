#!/bin/bash
# Nsight Systems profiles on cuda4 (2x GTX TITAN X), all on idle GPUs.
source /etc/profile.d/modules.sh; module load cuda-12.6
W=~/p4/node/cuda4; R=$W/nsys; mkdir -p $R; cd $W
nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o pagerank ~/p4/src/pagerank.cu 2>&1 | grep -i error
D=/scratch/rvt2018/p4data; M=/scratch/rvt2018/mn
echo "others on GPUs: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" > $R/log.txt
prof() { local name=$1; shift; nsys profile -t cuda,osrt -s none --cpuctxsw=none -f true -o $R/$name "$@" >> $R/log.txt 2>&1
         nsys export --type sqlite -f true -o $R/$name.sqlite $R/$name.nsys-rep >> $R/log.txt 2>&1; echo "$name done" >> $R/log.txt; }
prof pr_rmat22_1gpu      ./pagerank run $D/rmat22.bin --gpus 1 --iters 10
prof pr_rmat22_2gpu_plain ./pagerank run $D/rmat22.bin --gpus 2 --iters 10 --method plain
prof pr_rmat22_2gpu_p2p   ./pagerank run $D/rmat22.bin --gpus 2 --iters 10 --method p2p
prof pr_rmat16_2gpu_p2p   ./pagerank run $D/rmat16.bin --gpus 2 --iters 10 --method p2p
prof pr_ef256_1gpu        ./pagerank run $M/rmat20_ef256.bin --gpus 1 --iters 10
prof pr_ef256_2gpu_p2p    ./pagerank run $M/rmat20_ef256.bin --gpus 2 --iters 10 --method p2p
prof pr_lj_2gpu_p2p       ./pagerank run $D/lj.bin --gpus 2 --iters 10 --method p2p
# two processes linked like two machines, network throttled to the measured CIMS rate (890 Mbit/s)
for sp in "edge 0.5,0.5" "vertex 0.8473,0.1527"; do set -- $sp
  CUDA_VISIBLE_DEVICES=1 nsys profile -t cuda,osrt -s none --cpuctxsw=none -f true -o $R/mn_lj_$1_r1 ./mn pr $M/lj.bin --iters 10 --rank 1 --nodes 2 --listen 46102 --next 46101 --layout 1,1 --w $2 --bw 890 >> $R/log.txt 2>&1 &
  CUDA_VISIBLE_DEVICES=0 nsys profile -t cuda,osrt -s none --cpuctxsw=none -f true -o $R/mn_lj_$1_r0 ./mn pr $M/lj.bin --iters 10 --rank 0 --nodes 2 --listen 46101 --next 46102 --layout 1,1 --w $2 --bw 890 >> $R/log.txt 2>&1
  wait
  for r in r0 r1; do nsys export --type sqlite -f true -o $R/mn_lj_$1_$r.sqlite $R/mn_lj_$1_$r.nsys-rep >> $R/log.txt 2>&1; done
  echo "mn_lj_$1 done" >> $R/log.txt
done
echo "others on GPUs after: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" >> $R/log.txt
echo "nsys all done" >> $R/log.txt
