---
status: Accepted
date: 2026-11-24
areas: multi-machine, model, measurement
touches: multinode/mn.cu, multinode/mn_nbody.sh, multinode/gpuusers.sh, multinode/mnrun.sh, analysis/mn_nbody.py, report/nbody_text.py, results/multinode/
supersedes: none
decision: "An all-pairs n-body program was added to mn as a blind test of the multi-machine model: predictions from 1-GPU runs only, committed before any timed multi-GPU run."
---

# D-021: N-body as a blind test of the multi-machine model

## Context

The multi-machine model (`analysis/mn_analyze.py`) was built and checked on the same programs it predicts.
A program it was not built from tests whether it predicts, rather than describes.
All-pairs n-body is in the application list of Matz and Fröning (GPGPU 2019, `docs/papers/`).
Its compute grows as N² while its exchange (all positions, every step) grows as N, so the model should predict a loss at small N and a win at large N, with a break-even body count in between.

## Decision

- **Program.** `mn nbody <bodies>` in `multinode/mn.cu`: seeded bodies (positions in [-1,1)³, velocities in [-0.5,0.5)³, total mass 1, softening ε² = 1e-4, dt = 0.01, semi-implicit Euler), float4 per body (x, y, z, mass).
  Each GPU owns a contiguous slice cut by `--w` (D-014).
  Every step: force kernel on my slice against all bodies, update, copy my slice to the host, ring all-gather of the positions between machines (`ring_allgather`, D-013), upload of every position the GPU does not own.
  One untimed warm-up step runs first and leaves the state unchanged.
- **Kernel.** Shared-memory tiles of 256 bodies, after Nyland, Harris and Prins, GPU Gems 3, ch. 31 (2007); idea only, our own code.
  The j-loop is cut into P chunks (grid.y), P chosen so that the GPU gets about SMs × 8 blocks, and a second kernel adds the P partial accelerations in a fixed order.
  This was chosen while writing the program, before any calibration run or prediction existed (commit `54b4f08`), so that a small slice still fills the GPU.
  Without it, a slice of a few thousand bodies would run as a handful of blocks, and its time would not shrink with the share.
  It is not a fit to the model; the model's assumption "1-GPU time × share" still fails when a slice is too small, which the report lists as a model limit.
- **Check.** `--check`, only on 12000 bodies (not a timed size): rank 0 runs the same 10 steps in double precision on the CPU.
  Pass: max |x − x_ref| < 1e-5 and max |v − v_ref| / max |v_ref − v0| < 1e-4.
  A numpy test on the cuda2 CPU gave 3e-7 for float32 against double, and 5e-3 when half the bodies saw last step's positions, so the check catches a broken exchange.
  Every run also prints position and velocity checksums.
- **Model, unchanged.** compute = max over GPUs of t1 × share plus the copy of my slice (16 B per body at 12 GB/s); network = (N−1)(α + B/β) with B the biggest machine's block and α, β from the network probe of `mn_clean.txt` (`fit_net`: 470 µs, 111.4 MB/s); local = upload of the other positions at 12 GB/s.
  t1 comes from the 1-GPU calibration (phase B of `multinode/mn_nbody.sh`).
  No term was added and nothing is fitted to n-body multi-GPU data.
- **Blind protocol.** `analysis/mn_nbody.py predict` writes `results/multinode/nbody_pred.csv` (every configuration, split and calibrated size) and `nbody_breakeven.csv`, and refuses to run once timed runs exist.
  Both files were committed before phase C started; the comparison reads the committed files, not a recomputation.
- **Runs.** `multinode/mn_nbody.sh`: phase B, sizes 8192 to 262144 on one GPU of each type, 3 repeats; phase C, 16384 to 262144 bodies on 6 of the configurations of `mn_all.sh` (2 to 7 GPUs, 1 to 4 machines), equal and speed-weighted split, 3 repeats.
  It builds into `~/p4/nbody/node/<host>/` (`mnrun.sh` takes `MNDIR`), so the shared `~/p4/node/` binaries stay as they were.
- **Other users' idle processes.** On 2026-11-24 another student's `gpu_holder` process held cuda5's GPU for hours at about 1% utilisation.
  The rule, agreed with the ML-training session so both use the same one: a run waits (up to 30 min) while any machine of its configuration has a process of ours or another user's process averaging 5% SM utilisation or more over 10 s (`nvidia-smi pmon`); processes under 5% are logged with PID, user and utilisation in the `RUN,` line, and those runs are judged by how well their repeats agree.
  `multinode/gpuusers.sh` implements it and only reads `nvidia-smi` and `ps`; it never touches another user's process.

## Not built

- A model term for n-body (for example GPU occupancy at small slices): a blind test must use the model as it was.
- Overlap of the exchange with the force computation: the other programs do not overlap either, and the model has no overlap term.
- Barnes-Hut or other O(N log N) methods: all-pairs is the program in the paper's list, and its compute-to-exchange ratio is the point of the test.

## Alternatives rejected

- **One j-loop per body (one block per 256 bodies).** At 16384 bodies on 7 GPUs a slice is about 2300 bodies, 9 blocks for 80 SMs; time would be set by block count, not share, and the test would measure occupancy instead of the network.
- **atomicAdd of partial accelerations.** Faster to write, but the sum order changes between runs, so repeats would not give the same checksum.
- **Check against a 1-GPU run only.** A CPU double-precision reference is stricter, and the 1-GPU run is then checked too; the checksums still show that every configuration agrees.
- **D-016's strict rule (wait while any other process exists).** With the holder on cuda5, every cuda5 run would wait 30 minutes and then run anyway.
- **Choosing body counts after seeing multi-GPU runs.** Sizes were fixed from the calibration and predictions only.

## Consequences

- The report must say that n-body runs used the 5% rule, not D-016's strict rule.
- `nbody_pred.csv` and `nbody_breakeven.csv` must never be regenerated after phase C; a new model version needs a new file name.
- The comparison reports error with no correction factor.

## Verification

- `--check` on 1 GPU (cuda2), 2 GPUs (cuda3), 4 machines with weights 3,2,1,1, and all 7 GPUs: max position error 2.76e-7, relative velocity error 3.65e-6, all OK (`results/multinode/nbody_check.txt`).
- Predictions: `results/multinode/nbody_pred.csv`, committed before `results/multinode/nbody.txt` had any phase C line.
- Comparison: `analysis/mn_nbody.py` writes `report/nbody_data.json`; the report section is built from it (`report/nbody_text.py`).
