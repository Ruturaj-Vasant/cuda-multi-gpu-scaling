Raw results (one folder per machine). Analysis: python3 analysis/build_all.py (needs numpy, matplotlib).

  size.txt     PageRank, R-MAT 2^16..2^27 vertices, 1 GPU and 2 GPUs x 4 copy methods, 3 repeats ("CSV," lines)
  ef.txt       PageRank, 2^22 vertices with 2..32 edges per vertex, roadNet-CA, LiveJournal (+ CPU baselines on cuda4)
  strag.txt    split fraction 50..90% with GPU1 alone / +1 / +2 noise jobs (label after "CSV,")
  suite.txt    benchmark suite ("SUITE," lines)
  probe*.txt   tests/devprobe output (probe2 = extended version with the warp-step probes)
  swap.txt     tests/swapprobe output        sigma.txt  slowdown of GPU1 under 0/1/2 noise jobs
  link.txt     tests/linktest output         cpu.txt    CPU baselines (1, half, all threads)
  gstats.txt   tests/graphstats output for every graph (vertices/edges/critical warp steps per split)
  cuda4/friendster.txt   Friendster (3.6 G edges): 1 GPU out of memory, 2 GPUs x 4 methods
  cuda4/correctness.txt  every configuration of 5 graphs checked against the CPU reference

IMPORTANT (cuda2): another user's GPU jobs ran on cuda2 from about 16:35 on 2026-11-21. cuda2's ef.txt,
strag.txt and suite.txt are therefore disturbed (their GPU time includes time slices of the other job) and are
NOT used by the analysis; for rmat27 only the re-run without other GPU processes would be used. All files of
cuda3 and cuda4 passed the repeat audit (analysis/audit.py: no configuration whose repeats differ by > 20%).
