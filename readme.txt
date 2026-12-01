The Path to Multi-GPU Systems -- Ruturaj Tambe (rvt2018)
==========================================================

Everything runs on the CIMS CUDA machines (cuda2, cuda3, cuda4 have 2 GPUs each; cuda5 has 1).
Only the CUDA toolkit (including its cuBLAS, used by mn) and gcc are needed (no other libraries).

    module load cuda-12.6          # CUDA 13 dropped the TITAN V (sm_70) and TITAN X (sm_52)

Files
-----
  pagerank/pagerank.cu      main application: PageRank on CPU / 1 GPU / 2 GPUs, 4 GPU-to-GPU copy methods
  pagerank/pagerank_cpu.cpp same PageRank, CPU only, for machines without CUDA (std::thread)
  suite/suite.cu            benchmark suite: Monte Carlo option pricing, prime sieve, heat stencil, streaming
  tests/linktest.cu         link check: P2P support, host<->GPU and GPU->GPU speed and latency
  tests/commtest.cu         setup cost, chunked copies, two-way copies, "busy" noise job for straggler tests
  tests/devprobe.cu         one-time GPU probe for the model (bandwidth, random gather, warp-per-row, launch)
  tests/swapprobe.cu        one-time link probe for the model (two-way swap time vs. size, per copy method)
  tests/graphstats.cpp      graph traits for the model (vertices, edges, largest in-degree per GPU part)
  scripts/quick_start.sh    builds everything into bin/<host>/ and runs the quick start with every check on
  scripts/node_all.sh       runs the complete experiment set on one machine (see "The experiment scripts as run")
  scripts/score_machine.sh  the machine card of one CIMS host (results/machines/)
  multinode/mn.cu           PageRank, heat stencil, Monte Carlo, MLP training and n-body on 1..7 GPUs across several
                            machines (one process per machine, TCP ring); --bw <Mbit/s> emulates a slower link;
                            --check compares with a CPU (or 1-GPU) reference
  multinode/mnrun.sh        starts mn on several machines, linked through SSH tunnels
  multinode/mn_all.sh       complete multi-machine experiment; mn_extra.sh: model-guided split and slower links
  multinode/nsys_cuda4.sh   the Nsight Systems profiles (cuda4)
  multinode/mn_train.sh     data-parallel MLP training experiment (mn train); gpuidle.sh = idle check before each run
  multinode/mn_nbody.sh     the n-body blind test of the model (check, 1-GPU calibration, timed runs); gpuusers.sh
                            tells it whether another user is on a GPU
  analysis/*.py             summaries, the model and its accuracy, the rank tool (Python 3 + numpy + matplotlib)
  report/                   the report generator (make_report.py and its parts, the JSON data, the figures; reportlab)
  results/                  every raw result; results/multinode/provenance.txt shows the blind predictions came first
Comments tagged D-NNN refer to design-decision notes kept in the project repository (not part of this zip).

Build (on the machine you run on: each GPU type needs its own build)
-----
Extract the zip in your home folder (it is shared by all CIMS machines), cd into it, then:
    module load cuda-12.6
    B=bin/$(hostname -s); mkdir -p $B          # one binary folder per machine
    nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o $B/pagerank pagerank/pagerank.cu
    nvcc -O3 -std=c++17 -arch=native -o $B/suite suite/suite.cu
    nvcc -O3 -std=c++17 -arch=native -Xcompiler -fopenmp -o $B/mn multinode/mn.cu -lcublas -Xlinker -rpath,$CUDA_HOME/lib64
    for p in devprobe swapprobe commtest linktest; do nvcc -O3 -std=c++17 -arch=native -o $B/$p tests/$p.cu; done
    g++ -O2 -std=c++17 -o $B/graphstats tests/graphstats.cpp
    g++ -O3 -std=c++17 -pthread -o $B/pagerank_cpu pagerank/pagerank_cpu.cpp

Quick start (about 3 minutes)
-----------
    bash scripts/quick_start.sh                 # builds as above, runs the commands below, stops at the first failure
or by hand, after the build (big files go in /scratch, not in the home folder):
    D=/scratch/$USER/p4quick; mkdir -p $D
    $B/pagerank gen 22 16 $D/g22.bin                            # synthetic R-MAT graph, 4.2 M vertices, 67 M edges
    $B/pagerank run $D/g22.bin --gpus 1 --iters 30 --cpu        # 1 GPU, checked against the CPU result
    $B/pagerank run $D/g22.bin --gpus 2 --iters 30 --method chunk --cpu
    $B/suite heat 8192 --gpus 2 --iters 100 --method peer      # heat also runs a small elementwise CPU check
Every program exits with status 4 when one of its checks fails (it prints MISMATCH or BAD, after its result line),
and with another nonzero status on an error, so a script can stop or record the failure.

Real graphs (SNAP) are converted once:
    curl -o $D/soc-LiveJournal1.txt.gz https://snap.stanford.edu/data/soc-LiveJournal1.txt.gz
    $B/pagerank convert $D/soc-LiveJournal1.txt.gz $D/lj.bin

pagerank options
----------------
    run <graph.bin> --gpus 1|2 --iters K --method plain|chunk|peer|p2p --chunk BYTES --split F
                    --cpu (also run the CPU and compare)  --cpu-only  --threads T
      plain : copy through pinned host memory (GPU->host, then host->GPU)
      chunk : same, in 4 MiB pieces so both halves of the copy overlap
      peer  : cudaMemcpyPeerAsync without peer access (the driver picks the path)
      p2p   : direct GPU-to-GPU copy (only where cudaDeviceCanAccessPeer says yes: cuda3, cuda4)
      --split F : give GPU0 the fraction F of the edges (default: equal edges)
    Output: a readable summary plus one "CSV,..." line (setup, per-step time, compute, swap).

Several machines (Sections 5.5 and 5.6 of the report)
-----------------------------------------------------
Build mn on every machine you use (the build above, run on each machine, puts it in bin/<host>/mn).
Single machine, no network (any CUDA machine, 1 or 2 GPUs):
    $B/mn pr $D/g22.bin --iters 20 --layout 2 --check          # 2 GPUs of this machine, checked against the CPU
    $B/mn heat 16384 --iters 100 --layout 1 --check          # --check adds a small elementwise CPU check
    $B/mn nbody 12000 --iters 10 --layout 2 --check          # n-body on 2 GPUs, checked against a CPU double-precision run
Several machines: only SSH (port 22) is open between the CIMS machines, so the machines must be able to log into
each other without a password (log in with "ssh -A" and have your public key in ~/.ssh/authorized_keys).
mnrun.sh runs <MN_DIR>/<host>/mn on every machine, so point MN_DIR at the bin folder; graph paths must be absolute
and exist on every machine. Then, e.g.:
    export MN_DIR=$PWD/bin
    bash multinode/mnrun.sh "cuda3:0,1 cuda2:0,1 cuda4:0" even pr /scratch/$USER/p4quick/lj.bin --iters 20 --check
    bash multinode/mnrun.sh "cuda3:0 cuda4:0" even heat 16384 --iters 100 --bw 200      # link limited to 200 Mbit/s
    bash multinode/mnrun.sh "cuda3:0,1 cuda5:0" even train 64 --batch 1000 --iters 20 --check
Training: "mn train <H>" trains a 1024-H-16 MLP by synchronous data-parallel SGD (one global batch per step, split over
all GPUs; --batch B global batch, default 8192; --chunk C rows per pass inside a GPU). The gradient is summed by a ring
all-reduce across machines. --check compares the weights with a 1-GPU run of the same seed and batch (rel. L2 < 1e-4).
Output: one "MN,..." line (time per step, compute, network, local copies, check). mnrun.sh exits nonzero when any
machine's mn fails.

The experiment scripts as run (hours long; they expect the ~/p4 layout)
-----------------------------------------------------------------------
These are the scripts that produced the results in results/, kept as they were run (they also record a failed run as
a "# FAILED" or FAILED line). They expect sources and binaries in ~/p4 (the home folder, shared by all machines) and
the graphs in /scratch/rvt2018 on each machine; another user changes rvt2018 to their own name in those paths.
    scripts/node_all.sh <data dir>   complete one-machine experiment set (about 2.5 h); builds ~/p4/node/<host>/
    scripts/post_node.sh, scripts/clean_rerun.sh "<ef strag suite>"   follow-up runs with the binaries of node_all.sh
    multinode/mn_all.sh, mn_extra.sh complete multi-machine experiment; mn_extra.sh: model-guided split, slower links
    multinode/mn_train.sh build|check|B|C    training experiment;  multinode/mn_nbody.sh build|K|B|C    n-body
    multinode/nsys_cuda4.sh          the Nsight Systems profiles (cuda4)
Staging, once, from the extracted folder:
    mkdir -p ~/p4/src ~/p4/multinode ~/p4/train ~/p4/nbody ~/p4/mn_results
    cp pagerank/pagerank.cu suite/suite.cu tests/*.cu ~/p4/src/              # node_all.sh, nsys_cuda4.sh (flat sources)
    cp multinode/mn.cu multinode/mnrun.sh multinode/plans.txt ~/p4/multinode/  # mn_all.sh, mn_extra.sh
    cp multinode/mn.cu multinode/mnrun.sh multinode/gpuidle.sh ~/p4/train/    # mn_train.sh
    cp multinode/mn.cu multinode/mnrun.sh multinode/gpuusers.sh ~/p4/nbody/   # mn_nbody.sh
    cp results/multinode/mn_clean.txt ~/p4/mn_results/                         # mn_extra.sh reads its phase-B times
  Binaries: node_all.sh builds pagerank, suite and the probes in ~/p4/node/<host>/ (post_node.sh and clean_rerun.sh
  use them); mn_all.sh and mn_extra.sh build ~/p4/node/<host>/mn on every machine; "mn_train.sh build" and
  "mn_nbody.sh build" build ~/p4/train/node/<host>/mn and ~/p4/nbody/node/<host>/mn; nsys_cuda4.sh builds pagerank
  in ~/p4/node/cuda4 and uses the mn there.
  Graphs: node_all.sh makes its own in <data dir> (use /scratch/rvt2018/p4data, which post_node.sh, clean_rerun.sh and
  nsys_cuda4.sh read; nsys_cuda4.sh also reads lj.bin there: cp soc-LiveJournal1.bin lj.bin). The mn scripts read
  /scratch/rvt2018/mn/ on every machine; make it once per machine with:
    M=/scratch/rvt2018/mn; mkdir -p $M; export OMP_NUM_THREADS=48      # same thread count => identical R-MAT graphs
    $B/pagerank gen 22 16 $M/rmat22.bin; $B/pagerank gen 20 64 $M/rmat20_ef64.bin; $B/pagerank gen 20 256 $M/rmat20_ef256.bin
    $B/pagerank convert $D/soc-LiveJournal1.txt.gz $M/lj.bin
  The multi-machine scripts run on cuda4 after "ssh -A" (see above) and write ~/p4/mn_results/.

Model and report (from the extracted folder; reads results/, writes report/)
----------------
Needs Python 3 with numpy and matplotlib, and reportlab for the PDF.
    python3 analysis/build_all.py            # one-machine model, accuracy, figures -> report/data.json
    python3 analysis/mn_analyze.py           # multi-machine model, accuracy, figures -> report/mn_data.json
    python3 analysis/mn_train.py predict     # training: blind prediction from the 1-GPU runs (was run before the multi-GPU runs)
    python3 analysis/mn_train.py             # training: measured vs predicted -> report/train_data.json
    python3 analysis/mn_nbody.py             # n-body: measured vs the predictions in results/multinode/nbody_pred.csv
    python3 analysis/nsys_analyze.py         # Nsight Systems summaries -> report/nsys_data.json
    python3 report/make_report.py            # report/report.pdf (needs reportlab)

Rank tool
---------
Lists every setup of cuda2..cuda5 (one GPU, both GPUs of a machine, any mix across machines: 53 setups) for one
job, ranked by the model's predicted time per step, with the speedup over the fastest single GPU, a verdict
(faster / same within 5% / slower) and the measured time where that setup was run. Runs on the Mac or CIMS
(Python 3 with numpy), from the committed results; nothing runs on a GPU.
    python3 analysis/rank.py pr lj                          # PageRank on LiveJournal (graphs: lj, rmat22, rmat20_ef64, rmat20_ef256)
    python3 analysis/rank.py heat 16384 --bw 100            # heat 16384^2 with a 100 Mbit/s link between machines
    python3 analysis/rank.py train 2400 --batch 524288 --machines cuda3,cuda2,cuda5 --top 10
    python3 analysis/rank.py nbody 65536 --split even       # also mc 512, heat 4096; --split model for mc/heat/pr
                                                            # (--split model on a PageRank graph takes about 30 s)
A program we never ran: its ms per step on one GPU of each type, the bytes it exchanges per step, and the pattern
(none, halo = boundary rows, allgather = whole state every step, allreduce = gradient sum):
    python3 analysis/rank.py myprog 1 --t1 cuda2=8.1,cuda3=6.0,cuda4=19,cuda5=7.5 --bytes 1048576 --pattern halo
Each multi-GPU line also prints the split score S = (1-GPU time per step of the setup's fastest GPU) / (predicted
exchange + local copies per step). N equal GPUs with an even split pay only if S > N/(N-1); the rule is exact only for
equal GPUs and an even split (other setups are marked *), otherwise the full prediction decides.
Check the predicted rankings against the measured ones -> report/rank_data.json:
    python3 analysis/rank.py validate
Machine card of one CIMS host (GPUs, topology, CPU, the probes; under a minute; waits while another process uses a GPU):
    module load cuda-12.6; bash scripts/score_machine.sh     # -> results/machines/<host>.json and <host>.raw.txt
    python3 analysis/rank.py machines                         # all cards as one table
