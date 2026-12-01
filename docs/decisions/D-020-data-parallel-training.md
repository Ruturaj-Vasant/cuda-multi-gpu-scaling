---
status: Accepted
date: 2026-11-24
areas: multi-machine, communication, model, measurement
touches: multinode/mn.cu, multinode/mn_train.sh, multinode/gpuidle.sh, multinode/mnrun.sh, analysis/mn_train.py, report/train_text.py, results/multinode/
supersedes: none
decision: "Data-parallel training is a new mn program, a one-hidden-layer MLP trained by synchronous SGD with a ring all-reduce of the gradient, predicted blind by the multi-machine model before any multi-GPU run."
---

# D-020: Data-parallel MLP training as a blind test of the model

## Context

The multi-machine model (D-015) had only been tested on the programs it was built from.
A new program, predicted before it is run on more than one GPU, tests whether the model generalises.
Neural-network training is the common case behind the question "train on one GPU or spread it?", and Rodinia's backprop is in the application list of Matz and Fröning (GPGPU 2019, `docs/papers/Matz_Froning_GPGPU2019_NUMA_partitioned.pdf`), which we cite as precedent for using a training kernel in a multi-GPU study.

## Decision

- `mn train <H>` in `multinode/mn.cu` (`run_train`): an MLP with 1024 inputs, H hidden ReLU units and 16 outputs, trained with mean squared error against a fixed random teacher `y = tanh(x T)`.
  - Sample i of step s is generated on the GPU from its global index `s * batch + i`, so the data never depend on how the batch is split.
  - Matrix products use cuBLAS SGEMM (part of the CUDA 12.6 toolkit on CIMS, default FP32 math, no tensor cores).
  - The weights start from a seeded uniform draw with variance 1 / fan-in; the learning rate is `3 / (H + 1024)`, a fixed choice that keeps plain SGD stable for every H; it is not tuned for accuracy.
- Synchronous data-parallel SGD, in exact terms:
  - One global batch per step (`--batch`, default 8192), split over all GPUs in proportion to `--w` (D-014).
  - Each GPU computes the sum of its samples' gradients divided by the global batch, so the summed gradient is the global-batch gradient up to float summation order.
  - Every GPU applies the same update to the same weights; there are no stale weights and no asynchronous training.
  - Inside one GPU the local batch is processed in passes of at most `--chunk` rows (default 8192) that add into one gradient buffer. This only bounds memory: it is still one batch and one update per step, not gradient accumulation over several updates.
- Gradient exchange, per step: inside a machine GPU1 copies its gradient to GPU0 (`cudaMemcpyPeerAsync`) and GPU0 adds it; across machines GPU0 copies it to pinned host memory, the machines run a ring all-reduce (reduce-scatter, then all-gather, 2(N-1) steps of 1/N of the gradient each) over the TCP ring of D-012, and the sum goes back the same way.
  The reduce-scatter adds each received 1 MB piece on one CPU thread as it arrives.
- `--check` runs a 1-GPU reference of the whole global batch on rank 0's GPU0 with the same seed and steps, and passes when the relative L2 distance of the weights is below 1e-4, every GPU on every machine holds bitwise equal weights, the loss decreases, and the last loss matches the reference within 1e-4 relative.
- The experiment (`multinode/mn_train.sh`): a size sweep (H = 96, 480, 2400, 12288, 61440, gradient 0.4 to 256 MB, global batch 8192) and a batch sweep (H = 480 and 2400, global batch 8K, 32K, 128K, 512K); phase B runs each on one GPU of each type, phase C on the 8 configurations of `mn_all.sh`, equal and speed split, 3 repeats.
- The blind protocol: `python3 analysis/mn_train.py predict` writes `results/multinode/train_pred.csv` and `train_breakeven.csv` from phase B only, and they are committed before phase C starts; the comparison reads the committed file.
  The model: compute = phase-B time × share, plus 2 × gradient / 12 GB/s for the copies inside a machine with 2 GPUs and another 2 × gradient / 12 GB/s for GPU-host copies when there are several machines, plus `2(N-1)(alpha + gradient / (N beta))` with alpha 470 µs and beta 111.4 MB/s from the clean fit of `analysis/mn_analyze.py`.
- Idle rule (shared with the n-body runs): before each run, `multinode/gpuidle.sh` on every machine of the configuration; any process of our own user, or another user's process averaging 5% SM or more over 10 one-second samples, makes the run wait (up to 30 minutes, then it runs and is marked `BUSY`). Other users' processes under 5% are allowed and logged with their PID and use. This relaxes D-016's "no process at all" because another student held an idle 163 MB process on cuda5 for hours.
- Build: every `mn` build line now adds `-lcublas` and an rpath to the CUDA 12.6 libraries, because the shells that `mnrun.sh` opens do not load the module. The other programs' binaries now link cuBLAS without using it.
- `mnrun.sh` takes an optional `MN_DIR`, so the training binaries live in `~/p4/train/node/<host>/` and cannot clash with other work in `~/p4/node/`.
- `mnrun.sh` fails fast (commit e31ec7f). During phase C a random tunnel port on cuda3 was already in use: rank 0's tunnel exited, rank 0 gave up after 180 s, and rank 1 waited in `accept()` until it was killed by hand 15 minutes later. D-012's handshake does not cover this case, because nothing answers on the port. Now each rank checks its tunnel 2 s after starting it and exits with 8 if it is gone; `mnrun.sh` polls the ranks and, at the first failure, kills the other ranks' remote shells and their children by PID (each remote shell prints its PID first); a port collision is retried once with a fresh random base port. The command line and output are unchanged.
- `mn_train.sh` resumes: rerunning a phase skips every run already recorded (not `FAILED`), so a stopped experiment continues where it stopped. Phase C was paused once this way, between two runs, while the Mac that holds the SSH agent was offline.

## Not built

- Overlap of the exchange with the backward pass (bucketed all-reduce, as in PyTorch DDP): every exchange starts after the whole backward pass, so the model's terms add.
- Convergence and accuracy: we measure time per step, not time to a target loss. A bigger global batch changes the optimisation (fewer updates per pass over the data); that effect is out of scope and stated as a limitation.
- Mixed precision, tensor cores, momentum or Adam: they change the compute and the bytes per weight, not the question.
- NCCL: not installed on CIMS.

## Alternatives rejected

- **A hand-written GEMM.** Much slower than cuBLAS, so compute would look cheaper relative to the network than it is in practice.
- **Gradient sum on the CPU for GPUs in one machine.** Summing 256 MB of floats per GPU on the host costs tens of milliseconds that a GPU add avoids.
- **Parameter server (all GPUs send to one machine).** Its link carries N times the gradient; the ring all-reduce sends 2(N-1)/N of it on every link.
- **A fixed global batch only.** At 111 MB/s every multi-machine configuration loses at every model size, because compute per gradient byte depends only on the batch; the batch sweep finds where spreading starts to pay.
- **A timeout on `accept()` in `mn.cu`.** It would also end the hang, but it changes the shared ring code of every program; the fix stays in the launcher.
- **A CIMS-only SSH key so runs survive the Mac going offline.** It would be a new key on the shared NFS home and needs Ruturaj's approval; pausing and resuming was enough.
- **An OpenMP add in the reduce-scatter.** Tried first: the idle OpenMP threads spin and slowed the SSH tunnel, making a 0.27 MB all-reduce on 2 machines take 6.1 ms instead of 4.1 ms (one-thread add). Found in the untimed checks, before any calibration run.

## Consequences

- The prediction file must never be regenerated after phase C; a model change goes in a new prediction file with its own commit, and the report states which file it uses.
- The speed weights for phase C come from phase B of the same results file, as in D-014.

## Verification

- `bash multinode/mn_train.sh check` (records in `results/multinode/train.txt`, phase `check`): 1 GPU, 2 GPUs split 3:1 with 300-row chunks, 2 machines 3:1, 3 machines with an odd batch of 3001, 4 machines / 7 GPUs with weights 1,2,3,1,2,1,1 and 100-row chunks. All passed: weights within 5e-8 relative L2 of the 1-GPU run, all replicas equal, loss decreasing.
- Blind protocol: the predictions (`train_pred.csv`, `train_breakeven.csv`) were committed in af5aa70 at 18:31 on 2026-11-24; phase C started at 18:38 (`~/p4/mn_results/progress.log`), after that commit. `analysis/mn_train.py` reads the committed files and never recomputes a prediction; the one post-hoc number (2 GPUs in one machine with the probed 5.5 GB/s peer rate) is labelled as such in the report.
- Results (`results/multinode/train.txt`, `report/train_data.json`): 132 phase-B and 528 phase-C runs, none started while another user's process was busy (91 phase-C runs logged a low-use process on cuda5), one `FAILED` run (the port collision) redone after the fix. Error of the blind prediction: 2% across machines (154 cases), 16% for 2 GPUs in one machine (22 cases, the copy between cuda3's GPUs ran at 5.7 GB/s, not the assumed 12 GB/s), 4% overall; 174 of 176 one-vs-many decisions right; measured break-even batches within 5% of the predicted ones on every multi-machine configuration.
